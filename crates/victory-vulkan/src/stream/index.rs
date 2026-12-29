//! Where a stream's few commands about images and its indirect commands lie, kept while it is recorded.
//!
//! The submission path looks for a handful of commands in every stream (stencil copies, clears, pass openings, indirect
//! arguments); each search walked all commands, which are cold in the cache by then. A stream that was built command by
//! command knows the places; one made from a list ([`Stream::from_commands`]) does not, and is walked as before.
//! `VICTORY_STREAM_INDEX=0` (runtime, no warm): every search walks.

use super::{Command, Stream};
use victory_blood::stream_opt_v2 as sov2;

/// Compact 1-byte command tag for AVX2 `u8x32.movemask` stream scanning.
#[inline]
pub(crate) fn command_tag(command: &Command) -> u8 {
    match command {
        Command::BindPipeline { point: ash::vk::PipelineBindPoint::GRAPHICS, .. } => {
            sov2::TAG_BIND_GFX
        }
        Command::BindPipeline { .. }
        | Command::PushConstants { .. }
        | Command::BindHeaps(_)
        | Command::SetDescriptorOffsets { .. }
        | Command::BindDescriptorSets { .. }
        | Command::PushDescriptorBuffer { .. }
        | Command::SetViewport(_)
        | Command::SetScissor(_)
        | Command::SetStencilReference(_)
        | Command::DispatchHint(_)
        | Command::Dynamic(_)
        | Command::BindVertexBuffers { .. }
        | Command::BindIndexBuffer { .. } => sov2::TAG_PURE,
        Command::ClearTarget { .. } => sov2::TAG_CLEAR,
        Command::Barrier(_) => sov2::TAG_BARRIER,
        Command::EndRendering => sov2::TAG_END_RENDER,
        Command::BeginTarget { .. } => sov2::TAG_BEGIN_TGT,
        Command::BeginRendering { .. } => sov2::TAG_BEGIN_REND,
        Command::CopyMemory(_)
        | Command::Dispatch { .. }
        | Command::DispatchIndirect { .. }
        | Command::CopyImageRegion(_)
        | Command::CopyDepthFromImage(_)
        | Command::CopyImageToBuffer(_) => sov2::TAG_OUTSIDE_OK,
        Command::BeginConditional { .. } => sov2::TAG_BEGIN_COND,
        _ => sov2::TAG_OTHER,
    }
}

/// Cached check that `VICTORY_BISECT` is inactive (matches `bisect::active()`'s `OnceLock`).
#[inline]
pub(crate) fn bisect_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| crate::bisect::active_spec().is_none())
}

/// The places, ascending.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Index {
    images: Vec<u32>,
    indirect: Vec<u32>,
    dispatches: bool,
}

/// What a command counts as here.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Nothing,
    Image,
    Dispatch,
    Indirect,
    DispatchIndirect,
}

#[inline]
fn class(command: &Command) -> Class {
    match command {
        Command::BeginRendering { .. }
        | Command::EndRendering
        | Command::BeginTarget { .. }
        | Command::ClearTarget { .. }
        | Command::ClearColorImage { .. }
        | Command::CopyBufferToImage { .. }
        | Command::CopyImage { .. }
        | Command::CopyImageRegion(_)
        | Command::CopyDepthFromImage(_)
        | Command::CopyImageToBuffer(_) => Class::Image,
        Command::Dispatch { .. } => Class::Dispatch,
        Command::DispatchIndirect { .. } => Class::DispatchIndirect,
        Command::DrawIndirect { .. }
        | Command::DrawIndexedIndirect { .. }
        | Command::DrawIndirectCount { .. }
        | Command::DrawIndexedIndirectCount { .. }
        | Command::DrawMeshTasksIndirect { .. }
        | Command::DrawMeshTasksIndirectCount { .. } => Class::Indirect,
        _ => Class::Nothing,
    }
}

impl Index {
    /// The index of `commands`, by a walk.
    pub fn of(commands: &[Command]) -> Index {
        let mut index = Index::default();
        for (at, command) in commands.iter().enumerate() {
            index.note(at, command);
        }
        index
    }

    #[inline]
    pub(super) fn note(&mut self, at: usize, command: &Command) {
        match class(command) {
            Class::Nothing => {}
            Class::Image => self.images.push(at as u32),
            Class::Dispatch => self.dispatches = true,
            Class::Indirect => self.indirect.push(at as u32),
            Class::DispatchIndirect => {
                self.dispatches = true;
                self.indirect.push(at as u32);
            }
        }
    }

    pub(super) fn clear(&mut self) {
        self.images.clear();
        self.indirect.clear();
        self.dispatches = false;
    }

    /// Pass openings and ends, clears, and copies from or to an image (barriers not).
    pub fn images(&self) -> &[u32] {
        &self.images
    }

    /// Draws and dispatches that read their arguments from a buffer.
    pub fn indirect(&self) -> &[u32] {
        &self.indirect
    }

    /// Whether there is any dispatch, indirect ones included.
    pub fn dispatches(&self) -> bool {
        self.dispatches
    }
}

/// An index following its commands into a longer list, in order.
pub struct Moving {
    index: Index,
    image: usize,
    indirect: usize,
}

impl Moving {
    pub fn new(index: Index) -> Moving {
        Moving { index, image: 0, indirect: 0 }
    }

    /// Command `from` is at `to` now. Called with ascending `from`, for every command.
    #[inline]
    pub fn moved(&mut self, from: usize, to: usize) {
        let step = |places: &mut [u32], at: &mut usize| {
            if let Some(place) = places.get_mut(*at)
                && *place as usize == from
            {
                *place = to as u32;
                *at += 1;
            }
        };
        step(&mut self.index.images, &mut self.image);
        step(&mut self.index.indirect, &mut self.indirect);
    }

    pub fn done(self) -> Index {
        self.index
    }
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STREAM_INDEX").is_none_or(|v| v != "0"))
}

impl Stream {
    /// Where its commands of note lie; `None`: not known, walk [`Stream::commands`].
    #[inline]
    pub fn index(&self) -> Option<&Index> {
        (!self.unindexed && enabled()).then_some(&self.index)
    }

    /// Takes the index out, for a pass that rebuilds the stream ([`Moving`]).
    pub fn take_index(&mut self) -> Option<Index> {
        self.index()?;
        self.unindexed = true;
        Some(std::mem::take(&mut self.index))
    }

    /// `index` is what [`Index::of`] finds in this stream's commands.
    pub fn set_index(&mut self, index: Index) {
        debug_assert_eq!(index, Index::of(&self.commands), "a rebuilt stream's index");
        self.index = index;
        self.unindexed = false;
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::*;
    use crate::title_barrier::tests_live::{SHADING, UAV};

    fn some(n: u64) -> Command {
        let (buffer, count_buffer) = (vk::Buffer::null(), vk::Buffer::null());
        let (offset, count_offset, count, max_count) = (0, 0, 1, 1);
        match n % 14 {
            0 => Command::Dispatch { x: 1, y: 1, z: 1 },
            1 => Command::DispatchIndirect { buffer, offset },
            2 => Command::DrawIndirect { buffer, offset, count },
            3 => Command::DrawIndexedIndirect { buffer, offset, count },
            4 => Command::DrawMeshTasksIndirect { buffer, offset, count },
            5 => Command::DrawIndirectCount { buffer, offset, count_buffer, count_offset, max_count },
            6 => Command::DrawIndexedIndirectCount { buffer, offset, count_buffer, count_offset, max_count },
            7 => Command::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, max_count },
            8 => Command::EndRendering,
            9 => Command::BeginTarget { color: vec![], depth: None, extent: Default::default(), clear: [0.0; 4] },
            10 => Command::ClearColorImage { image: vk::Image::null(), layout: vk::ImageLayout::GENERAL, color: [0.0; 4] },
            11 => Command::Barrier(vec![crate::title_barrier::tests_live::barrier(SHADING, UAV, SHADING, UAV)]),
            12 => Command::Barrier(Vec::new()),
            _ => Command::SetStencilReference(1),
        }
    }

    fn random(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn a_recorded_streams_index_is_what_a_walk_finds() {
        let mut seed = 0x1234_5678_9abc_def1;
        let mut stream = Stream::new();
        for _ in 0..200 {
            stream.clear();
            for _ in 0..random(&mut seed) % 60 {
                stream.push(some(random(&mut seed)));
            }
            assert_eq!(stream.index(), Some(&Index::of(stream.commands())));
            assert_eq!(stream.clone().index(), stream.index());
        }
    }

    #[test]
    fn a_stream_of_a_list_knows_no_places_and_pushing_does_not_change_that() {
        let mut stream = Stream::from_commands(vec![some(1)]);
        stream.push(some(9));
        assert_eq!(stream.index(), None);
        stream.set_index(Index::of(stream.commands()));
        stream.push(some(2));
        assert_eq!(stream.index(), Some(&Index::of(stream.commands())));
        stream = Stream::from_commands(vec![some(1)]);
        stream.clear();
        assert_eq!(stream.index(), Some(&Index::default()), "an empty stream is known");
    }

    #[test]
    fn an_index_follows_its_commands() {
        let mut seed = 77;
        for _ in 0..200 {
            let mut stream = Stream::new();
            for _ in 0..random(&mut seed) % 60 {
                stream.push(some(random(&mut seed)));
            }
            let mut moving = Moving::new(stream.take_index().unwrap());
            assert_eq!(stream.index(), None);
            let mut out = Vec::new();
            for (from, command) in stream.into_commands().into_iter().enumerate() {
                moving.moved(from, out.len());
                out.push(command);
                out.extend((0..random(&mut seed) % 3).map(|_| some(13)));
            }
            let index = moving.done();
            assert_eq!(index, Index::of(&out));
        }
    }
}
