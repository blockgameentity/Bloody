//! Chunk windows in a replay. The capturing process imports title memory in
//! chunks (`VICTORY_PHYS_IMPORT`): one `VkBuffer` per 256 MiB chunk with many
//! windows of title memory at offsets inside it, and commands name
//! `(chunk buffer, offset)`. A replay imports each window on its own, so a
//! command's pair is rewritten to the buffer and offset the window got.
//!
//! CPU-only: [`Rebase`] is built from the placements the replay made and
//! [`Rebase::apply`] rewrites the commands before they are decoded.

use std::collections::HashMap;

use super::cmd::{CmdRec, DynRec};

/// Set on a handle key that names a replay buffer rather than a captured one.
pub const REPLAY_KEY: u64 = 1 << 63;

/// The key a command carries for the replay's raw buffer `raw`.
pub fn key_of(raw: u64) -> u64 {
    REPLAY_KEY | (raw & !REPLAY_KEY)
}

/// One window of a captured buffer and where the replay put it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    /// The captured buffer and the window's offset in it.
    pub buffer: u64,
    pub offset: u64,
    pub len: u64,
    /// The replay's raw buffer and the window's offset in it.
    pub new_buffer: u64,
    pub new_offset: u64,
}

/// The windows of every captured import buffer, by offset.
#[derive(Default)]
pub struct Rebase {
    by_buffer: HashMap<u64, Vec<Placed>>,
}

/// What [`Rebase::apply`] did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Applied {
    pub rewritten: u64,
    /// `(buffer, offset)` pairs in no window, first few only.
    pub misses: Vec<(u64, u64)>,
    pub miss_count: u64,
}

impl Rebase {
    pub fn new(placed: impl IntoIterator<Item = Placed>) -> Rebase {
        let mut by_buffer: HashMap<u64, Vec<Placed>> = HashMap::new();
        for p in placed {
            by_buffer.entry(p.buffer).or_default().push(p);
        }
        for v in by_buffer.values_mut() {
            v.sort_by_key(|p| p.offset);
        }
        Rebase { by_buffer }
    }

    /// The distinct replay buffers the windows landed in.
    pub fn replay_buffers(&self) -> Vec<u64> {
        let mut all: Vec<u64> = self.by_buffer.values().flatten().map(|p| p.new_buffer).collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    /// The replay buffer key and offset for `(buffer, offset)`: `None` when
    /// the buffer is not a chunk buffer, `Some(Err)` when it is but no window
    /// holds the offset.
    pub fn lookup(&self, buffer: u64, offset: u64) -> Option<Result<(u64, u64), ()>> {
        let v = self.by_buffer.get(&buffer)?;
        let i = v.partition_point(|p| p.offset <= offset).checked_sub(1);
        Some(match i.map(|i| v[i]) {
            Some(p) if offset < p.offset + p.len => Ok((key_of(p.new_buffer), p.new_offset + (offset - p.offset))),
            _ => Err(()),
        })
    }

    /// Rewrites every buffer/offset pair of `subs`.
    pub fn apply(&self, subs: &mut [Vec<CmdRec>]) -> Applied {
        let mut out = Applied::default();
        for rec in subs.iter_mut().flatten() {
            visit(rec, &mut |buffer, offset| match self.lookup(*buffer, *offset) {
                None => {}
                Some(Ok((key, off))) => {
                    (*buffer, *offset) = (key, off);
                    out.rewritten += 1;
                }
                Some(Err(())) => {
                    out.miss_count += 1;
                    if out.misses.len() < 8 {
                        out.misses.push((*buffer, *offset));
                    }
                    // Counted, and pointed at the buffer's first window so the stream still decodes.
                    if let Some(p) = self.by_buffer.get(buffer).and_then(|v| v.first()) {
                        (*buffer, *offset) = (key_of(p.new_buffer), p.new_offset);
                    }
                }
            });
        }
        out
    }
}

/// Calls `f` with each `(buffer, offset)` a command names.
pub fn visit(rec: &mut CmdRec, f: &mut dyn FnMut(&mut u64, &mut u64)) {
    match rec {
        CmdRec::PushDescriptorBuffer { buffer, offset, .. }
        | CmdRec::BindIndexBuffer { buffer, offset, .. }
        | CmdRec::DrawIndirect { buffer, offset, .. }
        | CmdRec::DrawMeshTasksIndirect { buffer, offset, .. }
        | CmdRec::DispatchIndirect { buffer, offset }
        | CmdRec::BeginConditional { buffer, offset, .. } => f(buffer, offset),
        CmdRec::DrawIndirectCount { buffer, offset, count_buffer, count_offset, .. }
        | CmdRec::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, .. } => {
            f(buffer, offset);
            f(count_buffer, count_offset);
        }
        CmdRec::BindVertexBuffers { buffers, .. } => buffers.iter_mut().for_each(|(b, o)| f(b, o)),
        CmdRec::Dynamic(DynRec::BindVertexBuffers2 { buffers, .. }) => {
            buffers.iter_mut().for_each(|b| f(&mut b.buffer, &mut b.offset));
        }
        CmdRec::CopyBuffer { src, src_offset, dst, dst_offset, .. } => {
            f(src, src_offset);
            f(dst, dst_offset);
        }
        CmdRec::CopyBufferToImage { src, src_offset, .. } => f(src, src_offset),
        CmdRec::CopyImageToBuffer { buffer, buffer_offset, .. } => f(buffer, buffer_offset),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::cmd::VBuf;

    fn table() -> Rebase {
        Rebase::new([
            Placed { buffer: 10, offset: 0x1000, len: 0x2000, new_buffer: 77, new_offset: 0 },
            Placed { buffer: 10, offset: 0x8000, len: 0x1000, new_buffer: 78, new_offset: 0x4000 },
            Placed { buffer: 11, offset: 0, len: 0x100, new_buffer: 79, new_offset: 0x40 },
        ])
    }

    #[test]
    fn an_offset_moves_into_the_window_it_is_in() {
        let t = table();
        assert_eq!(t.lookup(10, 0x1800), Some(Ok((key_of(77), 0x800))));
        assert_eq!(t.lookup(10, 0x8010), Some(Ok((key_of(78), 0x4010))));
        assert_eq!(t.lookup(11, 0xff), Some(Ok((key_of(79), 0x13f))));
        assert_eq!(t.lookup(10, 0x3000), Some(Err(())), "the gap after a window");
        assert_eq!(t.lookup(10, 0), Some(Err(())), "before the first");
        assert_eq!(t.lookup(99, 0), None, "a buffer that is not a chunk");
        assert_eq!(t.replay_buffers(), [77, 78, 79]);
    }

    #[test]
    fn every_command_shape_that_names_a_buffer_is_rewritten() {
        let mut subs = vec![vec![
            CmdRec::BindVertexBuffers { first: 0, buffers: vec![(10, 0x1000), (5, 4)] },
            CmdRec::Dynamic(DynRec::BindVertexBuffers2 {
                first: 0,
                buffers: vec![VBuf { buffer: 10, offset: 0x8000, size: None, stride: None }],
            }),
            CmdRec::DrawIndirectCount { buffer: 10, offset: 0x1004, count_buffer: 11, count_offset: 8, max_count: 1, indexed: false },
            CmdRec::CopyBuffer { src: 11, src_offset: 0, dst: 5, dst_offset: 9, size: 4 },
            CmdRec::DispatchIndirect { buffer: 10, offset: 0x5000 },
            CmdRec::Dispatch { x: 1, y: 1, z: 1 },
        ]];
        let done = table().apply(&mut subs);
        assert_eq!((done.rewritten, done.miss_count, done.misses.clone()), (5, 1, vec![(10, 0x5000)]));
        assert_eq!(subs[0][4], CmdRec::DispatchIndirect { buffer: key_of(77), offset: 0 }, "a miss still decodes, counted");
        assert_eq!(subs[0][0], CmdRec::BindVertexBuffers { first: 0, buffers: vec![(key_of(77), 0), (5, 4)] });
        match &subs[0][2] {
            CmdRec::DrawIndirectCount { buffer, offset, count_buffer, count_offset, .. } => {
                assert_eq!((*buffer, *offset, *count_buffer, *count_offset), (key_of(77), 4, key_of(79), 0x48));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(&subs[0][3], CmdRec::CopyBuffer { src, src_offset: 0x40, dst: 5, dst_offset: 9, .. } if *src == key_of(79)));
    }
}
