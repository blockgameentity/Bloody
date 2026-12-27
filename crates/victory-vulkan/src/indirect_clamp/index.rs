//! A finished [`Plan`](super::Plan) by command, without hashing (`VICTORY_RECORD_LEAN`): the recorder asks about
//! every command, and nearly every answer is "nothing here".

use super::{Map, Redirect};

const NONE: u32 = u32::MAX;

#[derive(Debug, Default)]
pub(super) struct Index {
    /// One bit a command: a batch is recorded in front of it.
    starts: Vec<u64>,
    /// By command: which of `redirects`, or `NONE`.
    slot: Vec<u32>,
    redirects: Vec<Redirect>,
}

impl Index {
    /// The index of a plan for `commands` commands.
    pub(super) fn new(commands: usize, at: &Map<usize, Vec<usize>>, by: &Map<usize, Redirect>) -> Index {
        let mut out = Index { starts: vec![0; commands / 64 + 1], slot: vec![NONE; commands], redirects: Vec::with_capacity(by.len()) };
        for (&command, batches) in at {
            if !batches.is_empty() {
                out.starts[command / 64] |= 1 << (command % 64);
            }
        }
        for (&command, &r) in by {
            out.slot[command] = out.redirects.len() as u32;
            out.redirects.push(r);
        }
        out
    }

    #[inline]
    pub(super) fn starts(&self, command: usize) -> bool {
        self.starts.get(command / 64).is_some_and(|w| w >> (command % 64) & 1 != 0)
    }

    #[inline]
    pub(super) fn redirect(&self, command: usize) -> Option<Redirect> {
        match self.slot.get(command) {
            Some(&s) if s != NONE => Some(self.redirects[s as usize]),
            _ => None,
        }
    }
}
