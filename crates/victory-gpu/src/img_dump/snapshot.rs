//! The recording half of an image dump: which images a draw or dispatch's tables name, where their
//! copies sit in one staging buffer, and the commands that make them (`super::after_work`).
//!
//! Two kinds of snapshot share this code. A **spec** (`VICTORY_DUMP_IMAGES=<shader>:<slots>`) copies
//! the images of its slots; an **after** snapshot (`VICTORY_DUMP_AFTER=<hash>`) copies the UAV
//! images (and RT0 of a draw) of every run of that producer in the open round, named
//! `<image>-after-<hash8>-<n>`, so one round holds the image right after its producer and again at
//! the consumer that reads it.

use std::collections::HashSet;

use victory_vulkan::copy_memory::{ImageToBuffer, MemoryCopy};

use super::{
    Command, Config, Entry, Job, KEPT, MAX_IMAGE_BYTES, MAX_TABLE_SLOTS, NOTE, NEXT, IMAGES, ROUND_END, STATE, TABLE, This, attachment,
    census, constants, dds, handles, image_view, layout, skip_note, stage, texels, write,
};
use crate::dump_mem;
use crate::target::ImageInfo;

use std::sync::atomic::Ordering::Relaxed;

/// What one snapshot asks for.
struct Want {
    /// Indices of the specs this work matches (empty for an after snapshot).
    hit: Vec<usize>,
    /// `Some((hash, n))` for an after snapshot: the producer's hash as typed and this run's number.
    after: Option<(String, u64)>,
}

impl Want {
    fn slot(&self, cfg: &Config, slot: u64) -> bool {
        self.after.is_some() || self.hit.iter().any(|&i| cfg.specs[i].slots.as_ref().is_none_or(|s| s.contains(&slot)))
    }

    fn asks(&self, cfg: &Config, slot: u64) -> bool {
        self.after.is_none() && self.hit.iter().any(|&i| cfg.specs[i].slots.as_ref().is_some_and(|s| s.contains(&slot)))
    }

    fn name(&self, name: &str) -> String {
        match &self.after {
            Some((hash, n)) => layout::after_name(name, hash, *n),
            None => name.to_owned(),
        }
    }
}

/// The entries one image makes, starting at `total` (the next free staging byte, advanced): the image
/// itself (every slice of a 3D one that fits `cap`) and, for a depth-stencil image, its stencil aspect.
/// `slices_on` / `stencil_on` are the `VICTORY_DUMP_SLICES` / `VICTORY_DUMP_STENCIL` switches: off, this is
/// exactly the one slice-0, depth-only entry the dump always made.
pub(super) fn image_entries(
    name: &str,
    desc: &str,
    info: &ImageInfo,
    fmt: texels::Fmt,
    total: &mut u64,
    (slices_on, stencil_on): (bool, bool),
    cap: u64,
) -> Vec<Entry> {
    let slices = layout::slices_fitting(info.width, info.height, fmt.bytes(), if slices_on { info.depth } else { 1 }, cap);
    let bytes = layout::entry_bytes(info.width, info.height, slices, fmt.bytes());
    if info.width == 0 || info.height == 0 || bytes > cap {
        return Vec::new();
    }
    let mut out = Vec::new();
    let offset = total.next_multiple_of(16);
    *total = offset + bytes;
    let note = if slices > 1 { format!("{desc} slices={slices}") } else { desc.to_owned() };
    out.push(Entry {
        name: name.to_owned(),
        width: info.width,
        height: info.height,
        depth: slices,
        levels: 1,
        stencil: false,
        fmt: Some(fmt),
        image: (info.raw, info.bits),
        offset,
        bytes,
        desc: note,
    });
    if stencil_on && layout::has_stencil(info.bits) {
        let sfmt = layout::stencil_fmt();
        let sbytes = layout::entry_bytes(info.width, info.height, 1, sfmt.bytes());
        let offset = total.next_multiple_of(16);
        *total = offset + sbytes;
        out.push(Entry {
            name: layout::stencil_name(name),
            width: info.width,
            height: info.height,
            depth: 1,
            levels: 1,
            stencil: true,
            fmt: Some(sfmt),
            image: (info.raw, info.bits),
            offset,
            bytes: sbytes,
            desc: format!("{desc} stencil aspect (R8_UINT)"),
        });
    }
    out
}

/// A block-compressed texture as stored, partial edge blocks whole. Vulkan and the CPU sampler get its own format and texel extent.
fn block_entry(name: String, desc: String, info: &ImageInfo, levels: u32, total: &mut u64, cap: u64) -> Option<Entry> {
    if info.depth != 1 || info.width == 0 || info.height == 0 {
        return None;
    }
    let (4, 4, block) = victory_vulkan::footprint::block_size(handles::format(info.bits))? else { return None };
    let bytes = dds::chain(info.width, info.height, levels, block).last()?.1;
    if bytes > cap {
        return None;
    }
    let offset = total.checked_next_multiple_of(16)?;
    *total = offset.checked_add(bytes)?;
    Some(Entry {
        name, desc, width: info.width, height: info.height, depth: 1, levels, stencil: false,
        fmt: None, image: (info.raw, info.bits), offset, bytes,
    })
}

/// The copy that fills `e` into `buffer`.
pub(super) fn copy_of(e: &Entry, buffer: ash::vk::Buffer) -> ImageToBuffer {
    let copy = ImageToBuffer::rect(handles::image(e.image.0), handles::format(e.image.1), (e.width, e.height), buffer, e.offset)
        .row_length(if e.fmt.is_none() { 0 } else { e.width })
        .slices(e.depth);
    if e.stencil { copy.stencil_aspect() } else { copy }
}

/// The copies that fill `e` into `buffer`, one a level.
fn copies_of(e: &Entry, buffer: ash::vk::Buffer) -> Vec<ImageToBuffer> {
    let first = copy_of(e, buffer);
    let block = victory_vulkan::footprint::block_size(first.format).map_or(16, |b| b.2);
    if e.levels <= 1 {
        return vec![first];
    }
    let levels = dds::chain(e.width, e.height, e.levels, block).into_iter().zip(0..);
    levels.map(|((start, _, extent), l)| ImageToBuffer { extent, buffer_offset: e.offset + start, ..first }.sub(l, 0)).collect()
}

/// See `super::after_work`: the work was recorded on `this`; `cfg` is the dump's configuration.
pub(super) fn after_work(cfg: &Config, this: This, compute: bool, push: fn(This, Command)) {
    // The cap is per round (b20: a global cap of 64 let one 79-image MaterialTilesInitial dump starve
    // VS_TiledLighting and the 105 s round).
    if IMAGES.load(Relaxed) >= cfg.max_images && crate::frame::current() < ROUND_END.load(Relaxed) {
        return;
    }
    let label = if compute { crate::indirect_audit::current_compute_shader(this as usize).map(|t| t.1) } else { super::draw_label(this) };
    let Some(label) = label else {
        census(0, "no shader label for the work");
        return;
    };
    let wanted: Vec<usize> = (0..cfg.specs.len()).filter(|&i| label.contains(cfg.specs[i].needle.as_str())).collect();
    let after = layout::after_hit(&label, &cfg.after).map(str::to_owned);
    if wanted.is_empty() && after.is_none() {
        census(1, "label matches no spec");
        return;
    }
    let frame = crate::frame::current();
    let (dir, opened, hit, after_n) = {
        let mut st = STATE.lock();
        if super::round_dir(&mut st, cfg, frame, &label).is_none() {
            census(2, "no round open (dump time not reached or round closed)");
            return;
        }
        let Some(r) = st.round.as_mut() else { return };
        let hit: Vec<usize> = wanted.into_iter().filter(|i| r.available(*i, cfg.repeat)).collect();
        let after_n = after.as_ref().and_then(|h| r.next_after(h, cfg.after_max));
        if hit.is_empty() && after_n.is_none() {
            census(3, "every matching spec already fired this round");
            return;
        }
        (r.dir.clone(), r.frame, hit, after_n)
    };
    if !hit.is_empty() {
        let want = Want { hit, after: None };
        snapshot(cfg, this, compute, push, &label, frame, &dir, opened, &want);
    }
    if let (Some(hash), Some(n)) = (after, after_n) {
        let want = Want { hit: Vec::new(), after: Some((hash, n)) };
        snapshot(cfg, this, compute, push, &label, frame, &dir, opened, &want);
    }
}

#[allow(clippy::too_many_arguments)]
fn snapshot(cfg: &Config, this: This, compute: bool, push: fn(This, Command), label: &str, frame: u64, dir: &std::path::Path, opened: u64, want: &Want) {
    let mut skipped: Vec<String> = Vec::new();
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    let mut total = 0u64;
    let is_after = want.after.is_some();
    let paired = !compute && want.asks(cfg, attachment::PAIR);
    if !compute && (paired || want.asks(cfg, attachment::RT0) || is_after) {
        if let Some(mut entry) = attachment::first_color(this) {
            entry.name = want.name(&entry.name);
            total = entry.bytes;
            if paired {
                if !crate::list::vulkan(this).is_some_and(|l| attachment::ends_in_draw(l.stream())) {
                    return;
                }
                let mut before = entry.clone();
                before.name = "rt0-before".into();
                before.offset = total.next_multiple_of(16);
                total = before.offset + before.bytes;
                entries.push(entry);
                entries.push(before);
            } else {
                entries.push(entry);
            }
        } else {
            skipped.push("rt0: no readable single-layer base attachment".into());
        }
    }
    let needs_tables = is_after || cfg_needs_tables(cfg, &want.hit);
    let tables = if needs_tables { crate::list::roots::parameters_of(this, compute) } else { Default::default() };
    let switches = (layout::slices_wanted(), layout::stencil_wanted());
    for &(root, table) in &tables {
        let Some(end) = crate::resource::readable_end(table) else { continue };
        // An automatic sweep can otherwise copy UAVs from the next table and
        // exhaust the round before the consumer. Explicit specs stay readable.
        let count = is_after.then(|| crate::list::count_at(table)).flatten();
        for slot in 0..scan_slots(end.saturating_sub(table), count) {
            if !want.slot(cfg, slot) {
                continue;
            }
            let Some(v) = image_view(table + slot * 32) else {
                skipped.push(format!("r{root}s{slot}: not an image view"));
                continue;
            };
            // A producer's snapshot is what it writes.
            if is_after && !v.uav {
                continue;
            }
            let Some(info) = v.image else {
                skipped.push(format!("r{root}s{slot}: no GPU image (key {:#x})", v.key));
                continue;
            };
            if !seen.insert((info.raw, v.view_fmt)) {
                continue;
            }
            let name = want.name(&format!("r{root}s{slot}-{}", if v.uav { "uav" } else { "srv" }));
            let desc = format!("table+{:#x} {}", slot * 32, v.describe());
            if info.bits == 143 && v.view_fmt == 95 && !v.uav {
                entries.extend(block_entry(name, desc, &info, 1, &mut total, MAX_IMAGE_BYTES));
            } else if dds::dxgi(info.bits).is_some() && blocks_wanted() {
                entries.extend(block_entry(name, desc, &info, info.mips, &mut total, MAX_IMAGE_BYTES));
            } else if let Some(fmt) = texels::classify(info.bits) {
                entries.extend(image_entries(&name, &desc, &info, fmt, &mut total, switches, MAX_IMAGE_BYTES));
            } else {
                skipped.push(format!("r{root}s{slot}: format {} not readable", info.bits));
            }
        }
    }
    if entries.is_empty() {
        census(4, "no readable image slot");
        // The spec stays armed: a later frame of the round may have its images.
        skip_note(label, &skipped);
        return;
    }
    let Some(queue) = crate::record::shared() else { return };
    let constants = if is_after { None } else { constants::snapshot(this, compute, total.next_multiple_of(16)) };
    if let Some(cb) = &constants {
        total = cb.end();
    }
    // Taken before the spec counts as fired (b31d marked the TL spec fired, then lost the job silently
    // when the staging budget was held by jobs not yet written). A refused buffer retries at the next
    // draw; nothing grows the process past `VICTORY_DUMP_MEM_MIB` or the PSS room (`dump_mem`).
    let held = match stage::acquire(queue.device(), total + 16, write::window_need(&entries, constants.as_ref())) {
        Ok(h) => h,
        Err(why) => {
            census(4, "no staging buffer (budget or PSS room)");
            dump_mem::note_skip(&format!("image dump of {label} skipped: {why}"));
            return;
        }
    };
    let staging = &held.staging;
    let claimed = STATE.lock().round.as_mut().is_some_and(|r| r.frame == opened && (is_after || r.claim(&want.hit, cfg.repeat)));
    if !claimed {
        return;
    }
    let id = NEXT.fetch_add(1, Relaxed);
    // Record the before-copy first while the draw is still the last command.
    let before = entries.get(1).filter(|e| e.name == "rt0-before");
    for e in before.into_iter().chain(entries.iter().filter(|e| e.name != "rt0-before")) {
        if e.name == "rt0-before" {
            let copy = Command::CopyImageToBuffer(copy_of(e, staging.buffer()));
            let mut list = crate::list::vulkan(this).expect("recording list");
            attachment::before_draw(list.stream_mut(), copy);
        } else {
            copies_of(e, staging.buffer()).into_iter().for_each(|c| push(this, Command::CopyImageToBuffer(c)));
        }
    }
    if let Some(cb) = &constants {
        for copy in cb.copies(staging.buffer()) {
            push(this, copy);
        }
    }
    push(
        this,
        Command::CopyMemory(MemoryCopy {
            src: staging.buffer(),
            src_offset: total,
            dst: staging.buffer(),
            dst_offset: total + 8,
            size: 8,
            note: NOTE | id,
        }),
    );
    IMAGES.fetch_add(entries.len() as u64, Relaxed);
    let job = Job { frame, dir: dir.to_owned(), label: label.to_owned(), entries, held, constants };
    let mut table = TABLE.lock();
    let (jobs, order) = table.get_or_insert_with(|| (std::collections::HashMap::new(), Vec::new()));
    jobs.insert(id, job);
    order.push(id);
    while order.len() > KEPT {
        let old = order.remove(0);
        jobs.remove(&old);
    }
}

/// `VICTORY_DUMP_BLOCKS` (default on; `0` = block-compressed textures are skipped, as before).
fn blocks_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DUMP_BLOCKS").is_none_or(|v| v != "0"))
}

fn scan_slots(readable: u64, count: Option<u64>) -> u64 {
    let bound = count.filter(|&n| n > 0).unwrap_or(MAX_TABLE_SLOTS);
    (readable / 32).min(MAX_TABLE_SLOTS).min(bound)
}

fn cfg_needs_tables(cfg: &Config, hit: &[usize]) -> bool {
    hit.iter().any(|&i| cfg.specs[i].slots.as_ref().is_none_or(|s| s.iter().any(|&v| v < MAX_TABLE_SLOTS)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{self, Handle};

    #[test]
    fn bc6h_stages_whole_blocks_with_a_tight_texel_extent() {
        let mut total = 3;
        let image = info(143, 5, 9, 1);
        assert!(block_entry("a".into(), "d".into(), &image, 1, &mut total, 95).is_none());
        assert_eq!(total, 3);
        let e = block_entry("a".into(), "d".into(), &image, 1, &mut total, 96).unwrap();
        assert_eq!((e.offset, e.bytes, total), (16, 96, 112));
        let copy = copy_of(&e, vk::Buffer::from_raw(1));
        assert_eq!((copy.extent, copy.row_length), ((5, 9), 0));
    }

    #[test]
    fn a_block_compressed_texture_is_copied_with_every_level() {
        let mut total = 5;
        let image = ImageInfo { mips: 9, ..info(133, 256, 256, 1) };
        let e = block_entry("a".into(), "d".into(), &image, image.mips, &mut total, 1 << 20).unwrap();
        let copies = copies_of(&e, vk::Buffer::from_raw(1));
        assert_eq!((copies.len(), e.offset, e.bytes), (9, 16, 43_704));
        assert_eq!((copies[1].sub, copies[1].extent, copies[1].buffer_offset), ((1, 0), (128, 128), 16 + 32_768));
        assert_eq!((copies[8].sub, copies[8].extent, copies[8].buffer_offset + 8), ((8, 0), (1, 1), total));
        // An uncompressed one keeps its one copy.
        let plain = image_entries("n", "d", &info(97, 64, 32, 1), texels::classify(97).unwrap(), &mut 0, (true, true), MAX_IMAGE_BYTES);
        assert_eq!(copies_of(&plain[0], vk::Buffer::from_raw(1)), [copy_of(&plain[0], vk::Buffer::from_raw(1))]);
    }

    #[test]
    fn producer_sweep_stops_before_neighboring_tables() {
        assert_eq!(scan_slots(16384, Some(18)), 18);
        assert_eq!(scan_slots(63, Some(18)), 1);
        assert_eq!(scan_slots(16384, None), MAX_TABLE_SLOTS);
        assert_eq!(scan_slots(16384, Some(0)), MAX_TABLE_SLOTS);
    }

    fn info(bits: i32, w: u32, h: u32, depth: u32) -> ImageInfo {
        ImageInfo { raw: 0x77, bits, width: w, height: h, mips: 1, layers: 1, depth }
    }

    #[test]
    fn a_3d_image_is_one_entry_of_all_its_slices_and_the_next_entry_starts_after_it() {
        let fmt = texels::classify(98).unwrap();
        let mut total = 0;
        let a = image_entries("r1s10-srv", "d", &info(98, 320, 180, 34), fmt, &mut total, (true, true), MAX_IMAGE_BYTES);
        assert_eq!(a.len(), 1);
        assert_eq!((a[0].depth, a[0].bytes, a[0].offset), (34, 34 * 230_400, 0));
        assert!(a[0].desc.contains("slices=34"));
        let b = image_entries("r1s11-srv", "d", &info(98, 8, 8, 1), fmt, &mut total, (true, true), MAX_IMAGE_BYTES);
        assert_eq!(b[0].offset, (34 * 230_400u64).next_multiple_of(16));
        assert_eq!(total, b[0].offset + 256);
        // Slice k of the entry sits where `slice_range` says, inside the entry's own bytes.
        let r = layout::slice_range(33, 320, 180, 4);
        assert_eq!(r.end as u64, a[0].bytes);
    }

    #[test]
    fn a_depth_stencil_image_adds_a_stencil_entry_of_one_byte_texels() {
        let fmt = texels::classify(130).unwrap();
        let mut total = 0;
        let e = image_entries("r0s54-srv", "d", &info(130, 2560, 1440, 1), fmt, &mut total, (true, true), MAX_IMAGE_BYTES);
        assert_eq!(e.len(), 2);
        assert_eq!((e[0].name.as_str(), e[0].bytes, e[0].stencil), ("r0s54-srv", 2560 * 1440 * 4, false));
        assert_eq!((e[1].name.as_str(), e[1].bytes, e[1].stencil, e[1].fmt.unwrap().bytes()), ("r0s54-srv-stencil", 2560 * 1440, true, 1));
        assert_eq!(e[1].offset, (2560u64 * 1440 * 4).next_multiple_of(16));
        let copy = copy_of(&e[1], vk::Buffer::from_raw(9));
        assert!(copy.stencil && region_aspect(&copy) == vk::ImageAspectFlags::STENCIL);
        assert_eq!((copy.buffer_offset, copy.row_length, copy.depth), (e[1].offset, 2560, 1));
        assert_eq!(region_aspect(&copy_of(&e[0], vk::Buffer::from_raw(9))), vk::ImageAspectFlags::DEPTH);
        // A depth-only format has no stencil entry.
        let d = image_entries("x", "d", &info(126, 4, 4, 1), texels::classify(126).unwrap(), &mut 0, (true, true), MAX_IMAGE_BYTES);
        assert_eq!(d.len(), 1);
    }

    fn region_aspect(c: &ImageToBuffer) -> vk::ImageAspectFlags {
        victory_vulkan::copy_memory::region(c).image_subresource.aspect_mask
    }

    #[test]
    fn with_the_switches_off_the_commands_are_the_old_ones() {
        // The old literal of `after_work` for a 2D colour image and a depth-stencil image.
        let old = |image: u64, bits: i32, w: u32, h: u32, offset: u64, buffer: vk::Buffer| ImageToBuffer {
            image: handles::image(image),
            format: handles::format(bits),
            sub: (0, 0),
            offset: (0, 0),
            extent: (w, h),
            buffer,
            buffer_offset: offset,
            row_length: w,
            grid: (0, 0),
            depth: 1,
            stencil: false,
        };
        let buf = vk::Buffer::from_raw(5);
        for (bits, w, h, d) in [(97, 64, 32, 1), (98, 320, 180, 34), (130, 2560, 1440, 1)] {
            let mut total = 0;
            let fmt = texels::classify(bits).unwrap();
            let e = image_entries("n", "d", &info(bits, w, h, d), fmt, &mut total, (false, false), MAX_IMAGE_BYTES);
            assert_eq!(e.len(), 1, "no stencil entry with the switch off");
            assert_eq!(e[0].depth, 1, "slice 0 only with the switch off");
            assert_eq!(copy_of(&e[0], buf), old(0x77, bits, w, h, 0, buf), "format {bits}");
            assert_eq!(e[0].bytes, u64::from(w) * u64::from(h) * fmt.bytes() as u64);
        }
        // A 2D image with the switches on is the same one entry and the same copy.
        let fmt = texels::classify(97).unwrap();
        let on = image_entries("n", "d", &info(97, 64, 32, 1), fmt, &mut 0, (true, true), MAX_IMAGE_BYTES);
        assert_eq!((on.len(), copy_of(&on[0], buf)), (1, old(0x77, 97, 64, 32, 0, buf)));
    }

    #[test]
    fn an_ultrawide_rgba32f_image_is_under_the_cap() {
        let fmt = texels::classify(109).unwrap();
        let e = image_entries("x", "d", &info(109, 3440, 1440, 1), fmt, &mut 0, (true, true), MAX_IMAGE_BYTES);
        assert_eq!((e.len(), e[0].bytes), (1, 3440 * 1440 * 16));
    }

    #[test]
    fn an_image_over_the_cap_is_skipped_and_a_cap_cuts_slices() {
        let fmt = texels::classify(98).unwrap();
        assert!(image_entries("x", "d", &info(98, 8192, 8192, 1), fmt, &mut 0, (true, true), 64 << 20).is_empty());
        let e = image_entries("x", "d", &info(98, 320, 180, 34), fmt, &mut 0, (true, true), 10 * 230_400);
        assert_eq!(e[0].depth, 10);
    }

    #[test]
    fn after_snapshots_are_named_for_their_producer_and_run() {
        let want = Want { hit: Vec::new(), after: Some(("0c9f3d9ebbfdbfb6".into(), 2)) };
        assert_eq!(want.name("r0s3-uav"), "r0s3-uav-after-0c9f3d9e-2");
        let plain = Want { hit: Vec::new(), after: None };
        assert_eq!(plain.name("rt0"), "rt0");
    }
}
