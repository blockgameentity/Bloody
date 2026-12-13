//! Which captured images one command's table descriptors name: the root block the command
//! reads (ring slice), the table pointer in a block slot, the stamped texture slot in word 6
//! of each 32-byte descriptor, and the Set 1 / Set 2 slot -> view -> image the capture kept.
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_SUB=<submission> ARCHDIFF_CMD=<command>
//! ARCHDIFF_TABLE=<block slot>:<byte offset>[:uav],... cargo nextest run -p victory-spirv-emit
//! capture_slots --run-ignored all --no-capture`. A `UsedResource` of `shader-info` gives the
//! block slot (`slot`) and the offset (`table_offset_dwords * 4`); `kind: Uav` takes `:uav`.

use std::collections::HashMap;
use std::fs::File;

use victory_vulkan::capture::model::memory_section;
use victory_vulkan::capture::{CmdRec, Opened};

/// The compute ring offset in force at `(sub, cmd)` (`ARCHDIFF_GRAPHICS=1`: the graphics one).
fn ring_at(open: &Opened<File>, sub: usize, cmd: usize) -> Option<u64> {
    let meta = &open.meta;
    let want = std::env::var_os("ARCHDIFF_GRAPHICS").is_none();
    let (mut ring, mut off, mut dynamic) = (None, None, None);
    let want = std::env::var_os("ARCHDIFF_GRAPHICS").is_none();
    for c in open.submissions.get(sub)?.iter().take(cmd) {
        match c {
            CmdRec::PushDescriptorBuffer { buffer, offset, compute, .. } if *compute == want && meta.buffers.iter().any(|b| b.handle == *buffer && b.kind == "ring") => {
                ring = Some(*offset);
            }
            CmdRec::SetDescriptorOffsets { offsets, compute, .. } if *compute == want => off = offsets.first().copied(),
            CmdRec::BindDescriptorSets { dynamic_offsets, compute, .. } if *compute == want && !dynamic_offsets.is_empty() => {
                dynamic = dynamic_offsets.first().map(|v| u64::from(*v));
            }
            _ => {}
        }
    }
    ring.or(off).or(dynamic)
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE, ARCHDIFF_SUB + ARCHDIFF_CMD (or ARCHDIFF_HASH) and ARCHDIFF_TABLE"]
fn capture_slots() {
    let var = |n: &str| std::env::var(n).ok();
    let (Some(path), Some(table)) = (var("ARCHDIFF_CAPTURE"), var("ARCHDIFF_TABLE")) else {
        return;
    };
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    // `ARCHDIFF_HASH=<hash>[:n]`: the n-th dispatch of that compute program, or with `ARCHDIFF_GRAPHICS=1` the
    // `ARCHDIFF_NTH`-th draw (default 0) under a pipeline holding that stage, in place of `ARCHDIFF_SUB`/`ARCHDIFF_CMD`.
    let (sub, cmd): (usize, usize) = match (var("ARCHDIFF_SUB"), var("ARCHDIFF_CMD"), var("ARCHDIFF_HASH")) {
        (Some(s), Some(c), _) => (s.parse().expect("ARCHDIFF_SUB"), c.parse().expect("ARCHDIFF_CMD")),
        (_, _, Some(h)) if var("ARCHDIFF_GRAPHICS").is_some() => {
            let nth: usize = var("ARCHDIFF_NTH").and_then(|v| v.parse().ok()).unwrap_or(0);
            super::capture_ps::nth_draw_of(&open, &h, nth).expect("no draw under a pipeline with that stage")
        }
        (_, _, Some(h)) => {
            let (hash, n) = h.split_once(':').map_or((h.as_str(), 0), |(a, b)| (a, b.parse().expect("ARCHDIFF_HASH n")));
            dispatch_of(&open, hash, n).unwrap_or_else(|| panic!("no dispatch {n} of {hash}"))
        }
        _ => return,
    };
    let meta = open.meta.clone();
    if std::env::var_os("ARCHDIFF_LIST").is_some() {
        for (i, c) in open.submissions[sub].iter().enumerate().take(cmd + 1) {
            match c {
                CmdRec::PushDescriptorBuffer { .. } | CmdRec::SetDescriptorOffsets { .. } | CmdRec::BindDescriptorSets { .. } | CmdRec::PushConstants { .. } | CmdRec::Dynamic(_) | CmdRec::BeginTarget { .. } | CmdRec::BindPipeline { .. } | CmdRec::Draw { .. } => println!("  #{i} {c:x?}"),
                _ => println!("  #{i} {}", c.name()),
            }
        }
    }
    let ring = ring_at(&open, sub, cmd).expect("no ring offset before the command");
    let whole = open.blob(&meta.ring.first().expect("a ring in the capture").section).expect("ring blob");
    let block: Vec<u64> = whole[ring as usize..(ring as usize + 1024).min(whole.len())].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    println!("submission {sub} command {cmd}: {}; ring offset {ring:#x}; block 0..8 {:x?}", open.submissions[sub][cmd].name(), &block[..8.min(block.len())]);
    // `ARCHDIFF_BLOCK=<i>,<j>,...`: more block slots (60 = the resource heap base, 64.. = packed root constants).
    for i in std::env::var("ARCHDIFF_BLOCK").unwrap_or_default().split(',').filter_map(|s| s.trim().parse::<usize>().ok()) {
        println!("  block[{i}] = {:#x}", block.get(i).copied().unwrap_or(0));
    }
    let mut ranges: Vec<(u64, u64, String, u64)> = meta.memory.iter().filter_map(|m| Some((m.device_address?, m.len, memory_section(m.base), m.base))).collect();
    ranges.sort();
    let host = open.blob(&meta.host_data_section).unwrap_or_default();
    let mut cache: HashMap<String, Vec<u8>> = HashMap::new();
    let mut read = |at: u64, n: usize| -> Option<Vec<u8>> {
        let i = ranges.partition_point(|r| r.0 <= at).checked_sub(1)?;
        let (base, len, section, title_base) = ranges[i].clone();
        if at + n as u64 > base + len {
            return None;
        }
        // The bytes as the submission saw them, when the capture kept them (`host_data`): table
        // memory is a transient the title rewrites within the frame.
        let title = title_base + (at - base);
        let kept = meta.host_data.iter().filter(|h| h.submission as usize <= sub && h.title <= title && title + n as u64 <= h.title + h.len).max_by_key(|h| h.submission);
        if std::env::var_os("ARCHDIFF_DEBUG").is_some() {
            let any = meta.host_data.iter().filter(|h| h.title <= title && title < h.title + h.len).map(|h| h.submission).collect::<Vec<_>>();
            println!("    read {at:#x} (title {title:#x}): kept by submissions {any:?}, used {:?}", kept.map(|h| h.submission));
        }
        if let Some(h) = kept {
            let from = (h.at + (title - h.title)) as usize;
            if let Some(b) = host.get(from..from + n) {
                return Some(b.to_vec());
            }
        }
        if !cache.contains_key(&section) {
            cache.insert(section.clone(), open.blob(&section).ok()?);
        }
        cache[&section].get((at - base) as usize..(at - base) as usize + n).map(<[u8]>::to_vec)
    };
    // `ARCHDIFF_RAW=<device address hex>:<bytes>,...`: the words at device addresses (a stamped
    // constant buffer's address is word 4 of its table entry, its byte size word 3).
    for entry in std::env::var("ARCHDIFF_RAW").unwrap_or_default().split(',').filter(|e| !e.is_empty()) {
        let (a, n) = entry.split_once(':').expect("addr:bytes");
        let at = u64::from_str_radix(a.trim_start_matches("0x"), 16).expect("hex address");
        let n: usize = n.parse().expect("bytes");
        match read(at, n) {
            Some(b) => {
                let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                for (i, row) in w.chunks(8).enumerate() {
                    println!("  raw {:#x}: {row:08x?}", at + i as u64 * 32);
                }
            }
            None => println!("  raw {at:#x}: not in a captured range"),
        }
    }
    let sampled: HashMap<u32, (u64, i32)> = meta.sampled_slots.iter().map(|(s, v, l)| (*s, (*v, *l))).collect();
    let storage: HashMap<u32, u64> = meta.storage_slots.iter().map(|(s, v)| (*s, *v)).collect();
    for entry in table.split(',') {
        let parts: Vec<&str> = entry.split(':').collect();
        let slot: usize = parts[0].parse().expect("block slot");
        let off = u64::from_str_radix(parts.get(1).copied().unwrap_or("0").trim_start_matches("0x"), 16).expect("hex offset");
        let uav = parts.get(2) == Some(&"uav");
        let base = block.get(slot).copied().unwrap_or(0);
        let Some(bytes) = read(base + off, 32) else {
            println!("  block[{slot}]={base:#x} +{off:#x}: not in a captured range");
            continue;
        };
        let w: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let enc = w[6];
        let tex = enc % crate::emitter::SAMPLED_COUNT; // placed ring slots are 131072 and up
        let view = if uav { storage.get(&tex).map(|v| (*v, -1)) } else { sampled.get(&tex).copied() };
        let what = view.map_or_else(
            || "no view in that slot".to_owned(),
            |(v, layout)| {
                let vr = meta.views.iter().find(|r| r.handle == v);
                let img = vr.and_then(|vr| meta.images.iter().find(|i| i.handle == vr.image));
                format!(
                    "view {v:#x} ({}, fmt {}, mips {}+{}, layout {layout}) of image {:#x} {}x{} fmt {} [{}]",
                    vr.map_or("?", |r| r.role.as_str()),
                    vr.map_or(-1, |r| r.format),
                    vr.map_or(0, |r| r.base_mip),
                    vr.map_or(0, |r| r.mips),
                    img.map_or(0, |i| i.handle),
                    img.map_or(0, |i| i.width),
                    img.map_or(0, |i| i.height),
                    img.map_or(-1, |i| i.format),
                    img.map_or("", |i| i.label.as_str())
                )
            },
        );
        println!("  block[{slot}]={base:#x} +{off:#x} {}: words {w:08x?} -> slot {tex} (enc {enc:#x}): {what}", if uav { "uav" } else { "srv" });
        println!("      {}", super::capture_ps::describe_t(&w));
    }
}

/// `ARCHDIFF_RT=<image handle>`: every pass of the capture that renders into the image, with the
/// attachment index it has there, and each draw's pipeline, write masks and blend enables.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_RT"]
fn capture_rt_writers() {
    let (Ok(path), Ok(image)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_RT")) else { return };
    let image = u64::from_str_radix(image.trim_start_matches("0x"), 16).expect("image handle");
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    for (s, sub) in open.submissions.iter().enumerate() {
        let (mut at, mut pipeline, mut masks, mut blend) = (None, 0u64, Vec::new(), Vec::new());
        let (mut eqs, mut constants) = (Vec::<[i32; 6]>::new(), [0f32; 4]);
        for (i, c) in sub.iter().enumerate() {
            match c {
                CmdRec::BeginTarget { color, .. } => {
                    at = color.iter().position(|a| a.0 == image);
                    if let Some(k) = at {
                        let formats: Vec<i32> = color.iter().map(|a| a.2).collect();
                        println!("sub {s} #{i}: pass with the image as attachment {k} of formats {formats:?}");
                    }
                }
                CmdRec::EndRendering => at = None,
                CmdRec::BindPipeline { compute: false, pipeline: p, .. } => pipeline = *p,
                CmdRec::Dynamic(victory_vulkan::capture::cmd::DynRec::WriteMask { masks: m, .. }) => masks.clone_from(m),
                CmdRec::Dynamic(victory_vulkan::capture::cmd::DynRec::BlendEnable { enable, .. }) => blend.clone_from(enable),
                CmdRec::Dynamic(victory_vulkan::capture::cmd::DynRec::BlendEquation { equations, .. }) => eqs.clone_from(equations),
                CmdRec::Dynamic(victory_vulkan::capture::cmd::DynRec::BlendConstants(c)) => constants = *c,
                CmdRec::Draw { .. }
                | CmdRec::DrawIndexed { .. }
                | CmdRec::DrawIndirect { .. }
                | CmdRec::DrawIndirectCount { .. }
                | CmdRec::DrawMeshTasks { .. }
                | CmdRec::DrawMeshTasksIndirect { .. }
                | CmdRec::DrawMeshTasksIndirectCount { .. }
                | CmdRec::MultiDraw { .. }
                | CmdRec::MultiDrawIndexed { .. } => {
                    if let Some(k) = at {
                        let shaders = open.meta.pipelines.iter().find(|p| p.handle == pipeline).map(|p| p.label.clone()).unwrap_or_default();
                        // Equation: `[src_color, dst_color, color_op, src_alpha, dst_alpha, alpha_op]` (Vk enums).
                        println!("  #{i} {} pipeline {pipeline:#x} {shaders} mask {:x?} blend {:?} eq {:?} constants {constants:?}", c.name(), masks.get(k), blend.get(k), eqs.get(k));
                    }
                }
                _ => {}
            }
        }
    }
}

/// `ARCHDIFF_IMAGE=<handle>[,...]`: every Set 1 / Set 2 slot and view that names the image.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_IMAGE"]
fn capture_image_slots() {
    let (Ok(path), Ok(images)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_IMAGE")) else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = &open.meta;
    for h in images.split(',').filter_map(|h| u64::from_str_radix(h.trim_start_matches("0x"), 16).ok()) {
        let img = meta.images.iter().find(|i| i.handle == h);
        println!("image {h:#x}: {:?}", img.map(|i| (i.width, i.height, i.format, i.usage, &i.label, &i.phase)));
        let views: Vec<_> = meta.views.iter().filter(|v| v.image == h).collect();
        for v in &views {
            let s1: Vec<u32> = meta.sampled_slots.iter().filter(|s| s.1 == v.handle).map(|s| s.0).collect();
            let s2: Vec<u32> = meta.storage_slots.iter().filter(|s| s.1 == v.handle).map(|s| s.0).collect();
            println!("  view {:#x} {} fmt {} aspect {:#x}: sampled slots {s1:?} storage slots {s2:?}", v.handle, v.role, v.format, v.aspect);
        }
        if let Some(label) = img.map(|i| i.label.split(" mip").next().unwrap_or("").to_owned()) {
            for o in meta.images.iter().filter(|o| o.handle != h && o.label.starts_with(&label) && !label.is_empty()) {
                println!("  same key: image {:#x} {}x{} fmt {} [{}]", o.handle, o.width, o.height, o.format, o.label);
            }
        }
    }
}

/// `ARCHDIFF_SLOT=<n>`: every dispatch and draw (submissions up to `ARCHDIFF_SUB`, default all) whose
/// root tables (block slots 0..4, first 8 KiB) hold a view record stamped with texture slot `n`.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_SLOT"]
fn capture_slot_users() {
    let (Ok(path), Ok(want)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_SLOT")) else { return };
    let want: u32 = want.parse().expect("slot");
    let last: usize = std::env::var("ARCHDIFF_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = open.meta.clone();
    let whole = open.blob(&meta.ring.first().expect("ring").section).expect("ring blob");
    let ranges: Vec<(u64, u64, String)> = {
        let mut r: Vec<_> = meta.memory.iter().filter_map(|m| Some((m.device_address?, m.len, memory_section(m.base)))).collect();
        r.sort();
        r
    };
    let mut cache: HashMap<String, Vec<u8>> = HashMap::new();
    let subs = open.submissions.clone();
    let mut seen = std::collections::BTreeSet::new();
    for (si, sub) in subs.iter().enumerate().take(last.saturating_add(1)) {
        let (mut ring, mut bound) = (None::<u64>, String::new());
        for (ci, c) in sub.iter().enumerate() {
            match c {
                CmdRec::BindDescriptorSets { dynamic_offsets, .. } if !dynamic_offsets.is_empty() => ring = dynamic_offsets.first().map(|v| u64::from(*v)),
                CmdRec::SetDescriptorOffsets { offsets, .. } => ring = offsets.first().copied(),
                CmdRec::BindPipeline { pipeline, .. } => {
                    bound = meta.pipelines.iter().find(|p| p.handle == *pipeline).map_or_else(String::new, |p| p.label.clone());
                }
                CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. } | CmdRec::Draw { .. } | CmdRec::DrawIndexed { .. } | CmdRec::DrawMeshTasksIndirect { .. } => {
                    let Some(r) = ring else { continue };
                    let Some(slice) = whole.get(r as usize..r as usize + 40) else { continue };
                    for (bs, p) in slice.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).enumerate() {
                        let Some(i) = ranges.partition_point(|x| x.0 <= p).checked_sub(1) else { continue };
                        let (base, len, section) = ranges[i].clone();
                        if p >= base + len {
                            continue;
                        }
                        if !cache.contains_key(&section) {
                            let Ok(b) = open.blob(&section) else { continue };
                            cache.insert(section.clone(), b);
                        }
                        let blob = &cache[&section];
                        let start = (p - base) as usize;
                        let end = (start + 8192).min(blob.len());
                        for at in (start..end.saturating_sub(31)).step_by(32) {
                            let w = |k: usize| u32::from_le_bytes(blob[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
                            if w(0) == 0x4549_5676 && w(6) & 0xffff == want && w(6) != 0 && seen.insert((si, ci, bs, at - start)) {
                                println!("sub {si} #{ci} {} [{bound}]: block[{bs}] +{:#x} enc {:#x}", c.name(), at - start, w(6));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// `ARCHDIFF_COPIES=1`: every image copy of the frame, with images named `[WxH fmt]`.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_COPIES"]
fn capture_copies() {
    let (Ok(path), Ok(_)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_COPIES")) else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = &open.meta;
    let name = |h: u64| meta.images.iter().find(|i| i.handle == h).map_or_else(|| format!("{h:#x}"), |i| format!("{h:#x}[{}x{} fmt {}]", i.width, i.height, i.format));
    for (si, sub) in open.submissions.iter().enumerate() {
        for (ci, c) in sub.iter().enumerate() {
            let line = match c {
                CmdRec::CopyImage { from, to, extent } => format!("{} -> {} {extent:?}", name(*from), name(*to)),
                CmdRec::CopyBuffer { src, src_offset, dst, dst_offset, size } => {
                    let b = |h: u64| meta.buffers.iter().find(|x| x.handle == h).map_or_else(|| format!("{h:#x}[not captured]"), |x| format!("{h:#x}[{} {} B base {:x?}]", x.kind, x.size, x.guest_base));
                    format!("{}+{src_offset:#x} -> {}+{dst_offset:#x} size {size:#x}", b(*src), b(*dst))
                }
                CmdRec::CopyImageRegion { .. } | CmdRec::CopyDepthFromImage { .. } | CmdRec::CopyBufferToImage { .. } | CmdRec::CopyImageToBuffer { .. } => {
                    let dbg = format!("{c:x?}");
                    let mut out = dbg.clone();
                    for i in &meta.images {
                        let h = format!("{:x}", i.handle);
                        if dbg.contains(&h) {
                            out = out.replace(&h, &format!("{h}[{}x{} fmt {}]", i.width, i.height, i.format));
                        }
                    }
                    out
                }
                _ => continue,
            };
            println!("sub {si} #{ci} {}: {line}", c.name());
        }
    }
}

/// `ARCHDIFF_VIEWS=<WxH>`: every view of images of that size, with role and mip range.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_VIEWS"]
fn capture_views() {
    let (Ok(path), Ok(size)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_VIEWS")) else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = &open.meta;
    let mut roles: HashMap<String, usize> = HashMap::new();
    for v in &meta.views {
        *roles.entry(v.role.split(':').next().unwrap_or("").to_owned()).or_default() += 1;
    }
    println!("view roles: {roles:?}");
    for i in meta.images.iter().filter(|i| format!("{}x{}", i.width, i.height) == size) {
        for v in meta.views.iter().filter(|v| v.image == i.handle) {
            let s1: Vec<u32> = meta.sampled_slots.iter().filter(|s| s.1 == v.handle).map(|s| s.0).collect();
            let s2: Vec<u32> = meta.storage_slots.iter().filter(|s| s.1 == v.handle).map(|s| s.0).collect();
            println!("image {:#x} fmt {} mips {}: view {:#x} role {} mips {}+{} set1 {s1:?} set2 {s2:?}", i.handle, i.format, i.mips, v.handle, v.role, v.base_mip, v.mips);
        }
    }
}

/// `ARCHDIFF_TARGET=<image>`: the submissions whose passes render into the image (colour or depth),
/// with each pass's command range and its draws by kind.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_TARGET"]
fn capture_target_passes() {
    let (Ok(path), Ok(img)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_TARGET")) else { return };
    let want = u64::from_str_radix(img.trim_start_matches("0x"), 16).expect("hex");
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    for (si, sub) in open.submissions.iter().enumerate() {
        let mut open_at: Option<usize> = None;
        let mut kinds: HashMap<&'static str, usize> = HashMap::new();
        // `ARCHDIFF_DYN=1`: the distinct depth/stencil states and stencil references set in the pass.
        let mut dyns: Vec<String> = Vec::new();
        let dyn_on = std::env::var_os("ARCHDIFF_DYN").is_some();
        for (ci, c) in sub.iter().enumerate() {
            match c {
                CmdRec::BeginTarget { color, depth, .. } => {
                    let dbg = format!("{color:x?} {depth:x?}");
                    open_at = dbg.contains(&format!("{want:x}")).then_some(ci);
                    kinds.clear();
                }
                CmdRec::EndRendering if open_at.is_some() => {
                    println!("sub {si} #{}..#{ci}: {kinds:?}", open_at.unwrap_or(0));
                    for d in dyns.drain(..) {
                        println!("    {d}");
                    }
                    open_at = None;
                }
                _ if open_at.is_some() => {
                    *kinds.entry(c.name()).or_default() += 1;
                    let t = format!("{c:?}");
                    if dyn_on && (t.contains("Stencil") || t.contains("Depth") || t.contains("Viewport")) && !dyns.contains(&t) {
                        dyns.push(t);
                    }
                }
                _ => {}
            }
        }
        if let Some(at) = open_at {
            println!("sub {si} #{at}..end: {kinds:?}");
            for d in dyns.drain(..) {
                println!("    {d}");
            }
        }
    }
}

/// `ARCHDIFF_TARGET=<image>`: every command naming the image (begin, clear, barrier, copy), in order.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_TARGET"]
fn capture_image_users() {
    let (Ok(path), Ok(img)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_TARGET")) else { return };
    let want = format!("{:x}", u64::from_str_radix(img.trim_start_matches("0x"), 16).expect("hex"));
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    for (si, sub) in open.submissions.iter().enumerate() {
        for (ci, c) in sub.iter().enumerate() {
            let text = format!("{c:x?}");
            if text.contains(&want) {
                println!("sub {si} #{ci} {}: {}", c.name(), text.chars().take(220).collect::<String>());
            }
        }
    }
}

/// `ARCHDIFF_EXTENT=<w>x<h>`: every captured image of that size (both phases), its label and its
/// first mip's texels as 32-bit words (`ARCHDIFF_WORDS`, default 64 shown, plus a count of non-zero
/// words). How a small table texture (a 20x12 tile mask) looked before and after the frame.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_EXTENT"]
fn capture_image_texels() {
    let (Ok(path), Ok(extent)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_EXTENT")) else { return };
    let Some((w, h)) = extent.split_once('x').and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))) else {
        return;
    };
    let shown = std::env::var("ARCHDIFF_WORDS").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize);
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    // `ARCHDIFF_LABEL=<text>`: only images whose label holds it (a target key, `0xf158ba`);
    // `ARCHDIFF_EXTENT=0x0` then takes any size.
    let label = std::env::var("ARCHDIFF_LABEL").ok();
    let images: Vec<_> = open
        .meta
        .images
        .iter()
        .filter(|i| (w == 0 || (i.width == w && i.height == h)) && label.as_ref().is_none_or(|l| i.label.contains(l.as_str())))
        .cloned()
        .collect();
    for i in images {
        print!("image {:#x} fmt {} mips {} layers {} {} [{}]", i.handle, i.format, i.mips, i.layers, i.phase, i.label);
        let Some(name) = i.content.as_deref() else {
            println!(": no content");
            continue;
        };
        let bytes = open.blob(name).expect("blob");
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let nonzero = words.iter().filter(|&&x| x != 0).count();
        println!(": {} B, {nonzero} of {} words non-zero", bytes.len(), words.len());
        // `ARCHDIFF_RAW=<dir>`: the bytes as `<handle>-<fmt>.raw`, for `magick -size WxH gray:`.
        if let Ok(dir) = std::env::var("ARCHDIFF_RAW") {
            let _ = std::fs::write(format!("{dir}/{:x}-{}.raw", i.handle, i.format), &bytes);
        }
        println!("  {:08x?}", &words[..words.len().min(shown)]);
        // `ARCHDIFF_HIST=8|16|32`: the 20 most frequent element values of that width.
        if let Some(bits) = std::env::var("ARCHDIFF_HIST").ok().and_then(|v| v.parse::<usize>().ok()) {
            let mut hist: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            let n = bits / 8;
            for c in bytes.chunks_exact(n.max(1)) {
                let v = c.iter().rev().fold(0u32, |a, &b| (a << 8) | u32::from(b));
                *hist.entry(v).or_default() += 1;
            }
            let mut top: Vec<_> = hist.into_iter().collect();
            top.sort_by(|a, b| b.1.cmp(&a.1));
            println!("  {} distinct; top {:x?}", top.len(), &top[..top.len().min(20)]);
        }
    }
}

/// `(submission, command)` of the `want`-th dispatch of the compute program `hash`.
fn dispatch_of(open: &Opened<File>, hash: &str, want: usize) -> Option<(usize, usize)> {
    let mut seen = 0usize;
    for (si, sub) in open.submissions.iter().enumerate() {
        let mut bound = None::<u64>;
        for (ci, c) in sub.iter().enumerate() {
            if let CmdRec::BindPipeline { compute: true, pipeline, .. } = c {
                bound = Some(*pipeline);
            }
            if matches!(c, CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. })
                && open.meta.pipelines.iter().any(|p| Some(p.handle) == bound && p.stages.iter().any(|s| s.hash == hash))
            {
                if seen == want {
                    return Some((si, ci));
                }
                seen += 1;
            }
        }
    }
    None
}
