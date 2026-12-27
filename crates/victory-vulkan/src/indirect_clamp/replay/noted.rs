//! What the commands between two clamp batches mean to the drain and the dedup cache.

use super::Replay;
use crate::indirect_clamp::precise::DispatchHint;
use crate::stream::Command;

/// Where the hint for the next dispatch stands, for the drain and for the cache.
#[derive(Default)]
pub(super) struct Hints {
    ahead: Option<usize>,
    dedup: Option<usize>,
}

fn hint(commands: &[Command], at: Option<usize>) -> Option<&DispatchHint> {
    match commands.get(at?)? {
        Command::DispatchHint(h) => Some(h),
        _ => None,
    }
}

impl Replay<'_> {
    /// Notes the commands before `upto` as work (once each), for the scoped drain and dedup cache.
    #[inline]
    pub fn note_work_upto(&mut self, commands: &[Command], upto: usize) {
        if (!self.scope_enabled && !self.dedup_enabled) || self.plan.batches.is_empty() {
            return;
        }
        let end = upto.min(commands.len());
        while self.noted < end {
            let at = self.noted;
            let cmd = &commands[at];
            let seen = self.scope_enabled && crate::bisect::enabled(cmd, at);
            if self.lean {
                self.note_lean(commands, at, seen);
            } else {
                if seen {
                    self.ahead.work(cmd);
                }
                if self.dedup_enabled {
                    self.dedup.note_work(cmd);
                }
            }
            self.noted += 1;
        }
    }

    /// One command, its hint read where it stands in the list and not cloned.
    fn note_lean(&mut self, commands: &[Command], at: usize, seen: bool) {
        let cmd = &commands[at];
        match cmd {
            Command::DispatchHint(_) => {
                if seen {
                    self.hints.ahead = Some(at);
                }
                self.hints.dedup = Some(at);
            }
            Command::BeginConditional { .. } | Command::EndConditional => self.hints.dedup = None,
            _ => {}
        }
        let dispatch = matches!(cmd, Command::Dispatch { .. } | Command::DispatchIndirect { .. });
        if seen {
            let h = if dispatch { hint(commands, self.hints.ahead.take()) } else { None };
            self.ahead.work_hinted(cmd, h);
        }
        if self.dedup_enabled {
            let h = if dispatch { hint(commands, self.hints.dedup.take()) } else { None };
            self.dedup.note_hinted(cmd, h, None);
        }
    }
}
