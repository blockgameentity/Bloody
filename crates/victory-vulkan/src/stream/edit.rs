//! Building a stream.

use super::*;

/// AVX2 Blood fast path for adjacent-barrier image-handle collision checks:
/// uses `barrier_v2::barriers_disjoint_images` up to 64 handles and
/// `stream_opt_v2::disjoint_images` (unbounded) beyond 64 handles.
#[inline]
fn can_coalesce_barriers_fast(prev: &[Barrier], next: &[Barrier]) -> bool {
    let bv2_ok = crate::title_barrier::later::barrier_v2_enabled();
    let sov2_ok = victory_blood::stream_opt_v2::enabled();
    if prev.len() >= 4 && next.len() >= 4 && (bv2_ok || sov2_ok) {
        if prev.len() <= 64 && next.len() <= 64 {
            let mut p_imgs = [0u64; 64];
            let mut n_imgs = [0u64; 64];
            let mut pn = 0usize;
            let mut nn = 0usize;
            for b in prev {
                if let Barrier::Image { image, .. } = b {
                    p_imgs[pn] = vk::Handle::as_raw(*image);
                    pn += 1;
                }
            }
            for b in next {
                if let Barrier::Image { image, .. } = b {
                    n_imgs[nn] = vk::Handle::as_raw(*image);
                    nn += 1;
                }
            }
            if pn == 0 || nn == 0 {
                return true;
            }
            if pn >= 4 && nn >= 4 {
                if bv2_ok {
                    return victory_blood::barrier_v2::barriers_disjoint_images(
                        &p_imgs[..pn],
                        &n_imgs[..nn],
                    );
                }
                return victory_blood::stream_opt_v2::disjoint_images(
                    &p_imgs[..pn],
                    &n_imgs[..nn],
                );
            }
            for &nh in &n_imgs[..nn] {
                if p_imgs[..pn].contains(&nh) {
                    return false;
                }
            }
            return true;
        }
        if sov2_ok {
            let p_imgs: smallvec::SmallVec<[u64; 64]> = prev
                .iter()
                .filter_map(|b| match b {
                    Barrier::Image { image, .. } => Some(vk::Handle::as_raw(*image)),
                    _ => None,
                })
                .collect();
            let n_imgs: smallvec::SmallVec<[u64; 64]> = next
                .iter()
                .filter_map(|b| match b {
                    Barrier::Image { image, .. } => Some(vk::Handle::as_raw(*image)),
                    _ => None,
                })
                .collect();
            if p_imgs.is_empty() || n_imgs.is_empty() {
                return true;
            }
            return victory_blood::stream_opt_v2::disjoint_images(&p_imgs, &n_imgs);
        }
    }
    can_coalesce_barriers(prev, next)
}

impl Stream {
    /// An empty stream.
    pub fn new() -> Stream {
        Stream::default()
    }

    /// Appends every command of `commands`, in order, coalescing adjacent
    /// `Command::Barrier` batches when enabled.
    pub fn extend(&mut self, commands: impl IntoIterator<Item = Command>) {
        for command in commands {
            self.push(command);
        }
    }

    /// Appends one command, coalescing adjacent `Command::Barrier` batches
    /// when O11 barrier coalescing is enabled (`VICTORY_BARRIER_COALESCE=0`
    /// opts out).
    pub fn push(&mut self, command: Command) {
        if let Command::Barrier(barriers) = command {
            self.barrier(barriers);
            return;
        }
        if self.tags.len() == self.commands.len() {
            let tag = index::command_tag(&command);
            if tag == victory_blood::stream_opt_v2::TAG_BEGIN_COND {
                self.has_cond = true;
            }
            self.tags.push(tag);
        }
        if !self.unindexed {
            self.index.note(self.commands.len(), &command);
        }
        self.commands.push(command);
    }

    /// Appends a barrier set, dropping an empty one and coalescing with a
    /// preceding `Command::Barrier` when no image transition conflicts.
    pub fn barrier(&mut self, barriers: Vec<Barrier>) {
        self.barrier_with_indirect_mark(barriers, false);
    }

    /// Appends a barrier set, optionally recording its 0-based `Command::Barrier`
    /// ordinal as widened without `D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT` (`0x200`).
    pub fn barrier_with_indirect_mark(&mut self, barriers: Vec<Barrier>, indirect_widened: bool) {
        self.barrier_with_enhanced_ranges(barriers, indirect_widened, None);
    }

    /// Appends a barrier set with optional per-resource enhanced barrier VA range metadata
    /// (`VICTORY_BARRIER_ENHANCED_RANGES=1`).
    pub fn barrier_with_enhanced_ranges(
        &mut self,
        barriers: Vec<Barrier>,
        indirect_widened: bool,
        enhanced_meta: Option<crate::barrier_ranges::enhanced::EnhancedMeta>,
    ) {
        if barriers.is_empty() {
            return;
        }
        if barrier_coalesce_enabled()
            && let Some(Command::Barrier(prev)) = self.commands.last_mut()
            && can_coalesce_barriers_fast(prev, &barriers)
        {
            let ordinal = self.barrier_count.saturating_sub(1);
            // (No marks without the census: nothing is looked at.)
            let new_covers_indirect = !indirect_widened
                && !self.widened_indirect.is_empty()
                && crate::command::barriers_cover_indirect_read(&barriers);
            crate::stream_opt::coalesce_barriers(prev, barriers);
            if new_covers_indirect {
                self.widened_indirect.retain(|&o| o != ordinal);
            } else if indirect_widened && self.widened_indirect.last() != Some(&ordinal) {
                self.widened_indirect.push(ordinal);
            }
            if let Some((last_ord, last_meta)) = self.enhanced_ranges.last_mut()
                && *last_ord == ordinal
            {
                match enhanced_meta.and_then(|m| last_meta.merge(&m)) {
                    Some(merged) => *last_meta = merged,
                    None => {
                        let _ = self.enhanced_ranges.pop();
                        crate::barrier_ranges::enhanced::note_coalesced_dropped();
                    }
                }
            }
            return;
        }
        let ordinal = self.barrier_count;
        self.barrier_count += 1;
        if self.tags.len() == self.commands.len() {
            self.tags.push(victory_blood::stream_opt_v2::TAG_BARRIER);
        }
        self.commands.push(Command::Barrier(barriers));
        if indirect_widened {
            self.widened_indirect.push(ordinal);
        }
        if let Some(meta) = enhanced_meta {
            self.enhanced_ranges.push((ordinal, meta));
        }
    }

    /// Sorted `(barrier_ordinal, EnhancedMeta)` entries (`VICTORY_BARRIER_ENHANCED_RANGES=1`).
    pub fn enhanced_ranges(&self) -> &[(usize, crate::barrier_ranges::enhanced::EnhancedMeta)] {
        &self.enhanced_ranges
    }

    /// Takes enhanced barrier range metadata out, for a pass that rebuilds the stream
    /// without adding, removing, or reordering `Command::Barrier` commands.
    pub fn take_enhanced_ranges(
        &mut self,
    ) -> Vec<(usize, crate::barrier_ranges::enhanced::EnhancedMeta)> {
        std::mem::take(&mut self.enhanced_ranges)
    }

    /// Restores enhanced barrier range metadata after a barrier-preserving stream rebuild.
    pub fn set_enhanced_ranges(
        &mut self,
        ranges: Vec<(usize, crate::barrier_ranges::enhanced::EnhancedMeta)>,
    ) {
        self.enhanced_ranges = ranges;
    }

    /// Sorted 0-based `Command::Barrier` ordinals widened without title `0x200`.
    pub fn widened_indirect_ordinals(&self) -> &[usize] {
        &self.widened_indirect
    }

    /// Takes the marks out, for a pass that rebuilds the stream.
    pub fn take_widened_indirect_ordinals(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.widened_indirect)
    }

    /// Restores widened-barrier ordinals after a pass that rebuilt the stream
    /// without adding, removing, or reordering `Command::Barrier` commands.
    pub fn set_widened_indirect_ordinals(&mut self, ordinals: Vec<usize>) {
        self.widened_indirect = ordinals;
    }

    /// The commands, in the order they were recorded.
    pub fn commands(&self) -> &[Command] {
        &self.commands
    }

    /// The commands, handed over: a caller that rebuilds a stream moves them
    /// instead of cloning each.
    pub fn into_commands(self) -> Vec<Command> {
        self.commands
    }

    /// A stream of `commands`, in that order.
    pub fn from_commands(commands: Vec<Command>) -> Stream {
        let barrier_count = if crate::command::indirect_census_enabled() {
            commands.iter().filter(|c| matches!(c, Command::Barrier(_))).count()
        } else {
            0
        };
        Stream {
            commands,
            entry: Default::default(),
            barrier_count,
            widened_indirect: Vec::new(),
            enhanced_ranges: Vec::new(),
            index: Index::default(),
            unindexed: true,
            tags: Vec::new(),
            has_cond: false,
        }
    }

    /// Compact 1-byte command tags when kept in lockstep with `commands` (`Stream::new` + `push`).
    #[inline]
    pub(crate) fn tags(&self) -> Option<&[u8]> {
        (self.tags.len() == self.commands.len()).then_some(&self.tags)
    }

    /// Whether any `BeginConditional` was recorded (meaningful when `tags().is_some()`).
    #[inline]
    pub(crate) fn has_cond(&self) -> bool {
        self.has_cond
    }

    /// A copy with other barriers is recorded in place of this stream.
    pub(crate) fn note_replaced(&self) {
        self.entry.replace();
    }

    #[cfg(test)]
    pub(crate) fn entry_steps(&self) -> Option<Box<[crate::title_barrier::entry::Step]>> {
        self.entry.take()
    }

    #[cfg(test)]
    pub(crate) fn entry_with_clamp(
        &self,
    ) -> (Option<Box<[crate::title_barrier::entry::Step]>>, Option<Box<crate::indirect_clamp::Plan>>) {
        self.entry.take_with_clamp()
    }

    /// How many commands the stream holds.
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    /// Whether nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// How many commands of each *kind* the stream holds, by the variant's
    /// name: what a run reports instead of the whole stream.
    pub fn counts(&self) -> std::collections::BTreeMap<&'static str, usize> {
        let mut counts = std::collections::BTreeMap::new();
        for command in &self.commands {
            *counts.entry(name_of(command)).or_insert(0) += 1;
        }
        counts
    }

    /// Forgets every command, keeping normal allocation while shrinking
    /// oversized spike capacity so a huge recording does not stay pinned.
    pub fn clear(&mut self) {
        const MAX_RETAINED_COMMANDS: usize = 4096;
        self.commands.clear();
        self.barrier_count = 0;
        self.widened_indirect.clear();
        self.enhanced_ranges.clear();
        self.index.clear();
        self.unindexed = false;
        self.tags.clear();
        self.has_cond = false;
        if self.commands.capacity() > MAX_RETAINED_COMMANDS {
            self.commands.shrink_to(MAX_RETAINED_COMMANDS);
        }
        if self.tags.capacity() > MAX_RETAINED_COMMANDS {
            self.tags.shrink_to(MAX_RETAINED_COMMANDS);
        }
    }

    /// Replays the stream onto `commands`, in order.
    ///
    /// `commands` must be recording (between `begin` and `end`), which only
    /// [`Ring::record`](crate::command::Ring::record) can arrange. The one
    /// error a replay can raise is an extension the device does not have, and
    /// it names the command that needed it.
    pub fn record(&self, commands: &CommandBuffer<'_>) -> Result<(), String> {
        self.record_with(commands, None)
    }
}
