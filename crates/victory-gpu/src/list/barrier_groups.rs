//! Enhanced barrier groups and the depth twins they end.

use super::*;

/// One of the title's barrier groups, laid out as the PC's
/// `D3D12_BARRIER_GROUP`: the kind of its barriers (0 global, 1 texture,
/// 2 buffer), how many, and where they are.
#[repr(C)]
pub(super) struct Group {
    pub(super) kind: u32,
    pub(super) count: u32,
    pub(super) barriers: *const u8,
}

/// What the barriers of a call say of unordered access (what shaders write).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GroupWrites {
    /// A barrier ends an unordered access: what shaders wrote is used next.
    /// Also what is not understood (a kind unknown, no groups given).
    Ended,
    /// Unordered access only begins.
    Begun,
    /// Other accesses and layouts alone.
    Other,
}

/// Each barrier of the groups as `(kind, [sync before, sync after, access
/// before, access after])`: barriers of all kinds begin with those four
/// (16, 64 and 40 bytes a global, texture and buffer barrier). `false` if
/// a group is not one of those kinds, and nothing more is read.
///
/// # Safety
/// `groups` holds `count` groups of the title, live for the call.
unsafe fn group_barriers(
    groups: *const u8,
    count: u32,
    mut each: impl FnMut(u32, [u32; 4]),
) -> Result<(), victory_vulkan::barrier_ask::GroupFail> {
    use victory_vulkan::barrier_ask::GroupFail;
    const SIZES: [usize; 3] = [16, 64, 40];
    if groups.is_null() {
        return Err(GroupFail::NullGroups);
    }
    // SAFETY: the caller's.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for g in groups {
        let Some(&size) = SIZES.get(g.kind as usize) else {
            return Err(GroupFail::UnknownKind);
        };
        if g.count > 0 && g.barriers.is_null() {
            return Err(GroupFail::NullBarriers);
        }
        for i in 0..g.count as usize {
            // SAFETY: `count` barriers of that size, each beginning with four 32-bit values.
            each(g.kind, unsafe { g.barriers.add(i * size).cast::<[u32; 4]>().read_unaligned() });
        }
    }
    Ok(())
}

/// What the groups say of unordered access ([`GroupWrites`]).
///
/// # Safety
/// As [`group_barriers`].
pub(super) unsafe fn group_writes(groups: *const u8, count: u32) -> GroupWrites {
    const UNORDERED: u32 = 0x10;
    let mut found = GroupWrites::Other;
    // SAFETY: the caller's.
    let known = unsafe {
        group_barriers(groups, count, |_, [_, _, before, after]| {
            if before & UNORDERED != 0 {
                found = GroupWrites::Ended;
            } else if after & UNORDERED != 0 && found == GroupWrites::Other {
                found = GroupWrites::Begun;
            }
        })
        .is_ok()
    };
    if known { found } else { GroupWrites::Ended }
}

/// Records scoped Vulkan memory barriers from D3D12 Enhanced Barrier groups,
/// falling back safely to `ALL_COMMANDS` when `groups` is null or unknown.
/// What `Barrier(groups)` records, read from the title's arrays at the call: the memory barrier, then the
/// depth-twin copies of the resources whose UAV writes ended.
#[derive(Default)]
pub(crate) struct Enhanced {
    pub(super) memory: EnhancedMemory,
    /// Depth resources whose UAV writes end here, with the planes the barrier names.
    pub(super) syncs: Vec<(This, u8)>,
    /// Those whose UAV writes begin here, and whether they already could be written (`twin_window.rs`; empty when it is off).
    pub(super) begun: Vec<(This, bool)>,
}

#[derive(Default)]
pub(super) enum EnhancedMemory {
    #[default]
    None,
    Full,
    One {
        barrier: victory_vulkan::command::Barrier,
        indirect_widened: bool,
    },
}

pub(super) fn enhanced_read(count: u32, groups: *const u8) -> Enhanced {
    let mut read = Enhanced::default();
    if count == 0 {
        return read;
    }
    if !skip_barriers() {
        let drop_split = victory_vulkan::title_barrier::split_begin_drop();
        let mut dropped = 0u64;
        let mut raw: smallvec::SmallVec<[[u32; 4]; 8]> = smallvec::SmallVec::new();
        // SAFETY: `groups` points to `count` title barrier groups (or null).
        let parsed = unsafe {
            group_barriers(groups, count, |kind, words| {
                victory_vulkan::barrier_ask::enhanced(kind, words);
                if drop_split && victory_vulkan::title_barrier::is_droppable_begin(words) {
                    dropped += 1;
                } else {
                    raw.push(words);
                }
            })
        };
        if let Err(reason) = parsed {
            victory_vulkan::barrier_ask::note_group_fail(reason);
            crate::target::twin_window::barrier_unread();
            read.memory = EnhancedMemory::Full;
            return read;
        }
        victory_vulkan::title_barrier::note_split_dropped(dropped);
        if let (Some(barrier), indirect_widened) = victory_vulkan::command::enhanced_memory_barrier_info(&raw) {
            read.memory = EnhancedMemory::One { barrier, indirect_widened };
        }
    }
    if !groups.is_null() && crate::target::alias_census::on() {
        // SAFETY: title passed `count` barrier groups for this call.
        unsafe { census_textures(groups, count) };
    }
    if !groups.is_null() && (crate::target::has_any_depth_uav_twin() || super::stamp_late::waiting()) {
        // SAFETY: title passed `count` barrier groups for this call.
        unsafe { collect_depth_twin_uav_ends(groups, count, &mut read.syncs, &mut read.begun) };
    }
    read
}

/// Tells the alias census every texture barrier of the groups (`VICTORY_ALIAS_CENSUS=1`).
///
/// # Safety
/// As [`group_barriers`]; the resources named are live.
unsafe fn census_textures(groups: *const u8, count: u32) {
    // SAFETY: the caller's.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for g in groups.iter().filter(|g| g.kind == 1 && !g.barriers.is_null()) {
        for i in 0..g.count as usize {
            // SAFETY: 64 bytes each: six words, the resource at 24, the subresource range at 32.
            unsafe {
                let base = g.barriers.add(i * 64);
                crate::target::alias_census::note_barrier(
                    base.add(24).cast::<This>().read_unaligned(),
                    base.cast::<[u32; 6]>().read_unaligned(),
                    base.add(32).cast::<[u32; 6]>().read_unaligned(),
                );
            }
        }
    }
}

pub(super) fn enhanced_apply(this: This, read: Enhanced) {
    match read.memory {
        EnhancedMemory::None => {}
        EnhancedMemory::Full => record_memory_barrier(this),
        EnhancedMemory::One { barrier, indirect_widened } => {
            if !this.is_null() {
                // SAFETY: same as `record`: the title passes one of our lists,
                // and it does not reset the list while recording into it.
                unsafe {
                    (*this.cast::<List>())
                        .vulkan
                        .lock()
                        .stream_mut()
                        .barrier_with_indirect_mark(vec![barrier], indirect_widened);
                }
            }
        }
    }
    if !read.syncs.is_empty() {
        sync_depth_uav_twins(this, &read.syncs, "barrier_groups");
    }
    begin_twin_windows(this, &read.begun);
}

/// Marks where shaders may write the stencil twins of `begun` (`twin_window.rs`).
pub(super) fn begin_twin_windows(this: This, begun: &[(This, bool)]) {
    for &(resource, from_uav) in begun {
        if let Some(mark) = crate::target::twin_window::begin(resource, from_uav) {
            record(this, mark);
        }
    }
}

/// Scans enhanced `D3D12_BARRIER_GROUP` texture barriers (`kind == 1`, 64 B)
/// for depth resources with a Vulkan UAV twin transitioning out of
/// `UNORDERED_ACCESS`, appending their `This` handles to `out`, and those going into it to `begun`.
///
/// # Safety
/// `groups` must point to `count` valid title `Group` headers whose texture
/// barrier arrays are readable for this call.
pub(crate) unsafe fn collect_depth_twin_uav_ends(
    groups: *const u8,
    count: u32,
    out: &mut Vec<(This, u8)>,
    begun: &mut Vec<(This, bool)>,
) {
    const TEXTURE_KIND: u32 = 1;
    const TEXTURE_SIZE: usize = 64;
    const ACC_UAV: u32 = 0x10;
    // D3D12_BARRIER_LAYOUT: UNORDERED_ACCESS = 3,
    // DIRECT_QUEUE_UNORDERED_ACCESS = 20, COMPUTE_QUEUE_UNORDERED_ACCESS = 26 (22 and 23
    // are DIRECT_QUEUE_COPY_SOURCE/COPY_DEST; the title logs 19 = DIRECT_QUEUE_GENERIC_READ
    // with access DEPTH_STENCIL_READ|SHADER_RESOURCE, which fits this numbering).
    let is_uav_layout = |layout: u32| matches!(layout, 3 | 20 | 26);
    if groups.is_null() || count == 0 {
        return;
    }
    // SAFETY: caller guarantees `groups` holds `count` `Group` entries.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for g in groups {
        if g.kind != TEXTURE_KIND || g.count == 0 || g.barriers.is_null() {
            continue;
        }
        for i in 0..g.count as usize {
            // SAFETY: each `D3D12_TEXTURE_BARRIER` is 64 bytes:
            // [SyncBefore, SyncAfter, AccessBefore, AccessAfter, LayoutBefore, LayoutAfter, pResource(u64), ...]
            let base = unsafe { g.barriers.add(i * TEXTURE_SIZE) };
            let header = unsafe { base.cast::<[u32; 6]>().read_unaligned() };
            // A begin half left out has no barrier for the copy to stand behind: the end half syncs.
            if victory_vulkan::title_barrier::split_begin_drop()
                && victory_vulkan::title_barrier::is_droppable_begin([header[0], header[1], header[2], header[3]])
            {
                continue;
            }
            let access_before = header[2];
            let access_after = header[3];
            let layout_before = header[4];
            let layout_after = header[5];
            let from_uav = (access_before & ACC_UAV) != 0 || is_uav_layout(layout_before);
            let to_uav = (access_after & ACC_UAV) != 0 || is_uav_layout(layout_after);
            let ended_uav = from_uav && !to_uav;
            let resource = unsafe { base.add(24).cast::<This>().read_unaligned() };
            if from_uav || to_uav {
                super::stamp_late::settle_for_twin(resource);
            }
            if !crate::target::has_depth_uav_twin(resource) {
                continue;
            }
            // SAFETY: as above; `D3D12_BARRIER_SUBRESOURCE_RANGE` follows the resource.
            let range = unsafe { base.add(32).cast::<[u32; 6]>().read_unaligned() };
            crate::target::note_twin_barrier(resource, "enhanced", header, range, ended_uav);
            if !ended_uav {
                if to_uav && crate::target::twin_window::on() {
                    begun.push((resource, from_uav));
                }
                continue;
            }
            let planes = crate::target::barrier_planes(range);
            match out.iter_mut().find(|s| s.0 == resource) {
                Some(s) => s.1 |= planes,
                None => out.push((resource, planes)),
            }
        }
    }
}

/// Emits `Command::CopyDepthFromImage` for each depth-UAV-twin resource whose
/// UAV writes just ended at a barrier.
pub(crate) fn sync_depth_uav_twins(this: This, resources: &[(This, u8)], via: &'static str) {
    for &(resource, planes) in resources {
        let copies = crate::target::depth_uav_twin_copy(resource, planes);
        crate::target::note_depth_twin_copies(&copies);
        for copy in copies {
        {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                tracing::info!(
                    n,
                    via,
                    resource = format_args!("{:#x}", resource as usize),
                    mode = ?copy.mode,
                    dst_format = ?copy.dst_format,
                    extent = ?copy.extent,
                    "syncing depth-plane UAV twin into depth plane on UAV barrier exit"
                );
            }
        }
        record(this, victory_vulkan::stream::Command::CopyDepthFromImage(copy));
        }
    }
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: scoped stage/access barriers from
/// the title's `SyncBefore`/`SyncAfter`/`AccessBefore`/`AccessAfter`.
pub(super) extern "win64" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_RECORD_BARRIER);
    if count == 0 {
        return;
    }
    let read = enhanced_read(count, groups);
    if matches!(read.memory, EnhancedMemory::None) && read.syncs.is_empty() && read.begun.is_empty() {
        return;
    }
    if defer::enabled() && !defer::replaying() {
        defer::take(this, || defer::Op::Enhanced(Box::new(read)));
        return;
    }
    enhanced_apply(this, read);
}
