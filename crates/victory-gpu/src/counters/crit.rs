//! Which stage timers also go to the critical-path trace (`VICTORY_CRIT_PATH`, `victory_core::critpath`).

use super::{STAGE_NAMES, Stage};

pub(super) const MODE_NONE: u8 = 0;
pub(super) const MODE_BURST: u8 = 1;
pub(super) const MODE_EXACT: u8 = 2;

/// How a stage is written to the trace (`MODE_NONE`: not at all). Exact spans are the single big hooks (a submit, a
/// slot wait); the table stamps of a job are one apportioned burst. The inner stages of those (`stamp`,
/// `view_decode`...) are left out: they are inside a recorded one, and millions a run.
#[inline]
pub(super) fn mode_code(stage: Stage) -> u8 {
    use Stage::*;
    match stage {
        TableStamp => MODE_BURST,
        Import | Texture | Publish | Submit | SubmitLock | SlotWait | Execute | TimelineWait | FenceBlock | PipeWait | Present
        | GpuDetile => MODE_EXACT,
        _ => MODE_NONE,
    }
}

#[inline]
pub(super) fn mode_from_code(code: u8) -> Option<victory_core::critpath::StageMode> {
    match code {
        MODE_BURST => Some(victory_core::critpath::StageMode::Burst),
        MODE_EXACT => Some(victory_core::critpath::StageMode::Exact),
        _ => None,
    }
}

/// The begin time and mode code of `stage`'s span (`(0, MODE_NONE)` when not recorded or off).
#[inline]
pub(super) fn begin(stage: Stage) -> (u64, u8) {
    let code = mode_code(stage);
    if code == MODE_NONE {
        return (0, MODE_NONE);
    }
    let begin = if code == MODE_EXACT {
        victory_core::critpath::stage_begin_exact()
    } else {
        victory_core::critpath::stage_begin()
    };
    if begin != 0 {
        static NAMES_SENT: std::sync::Once = std::sync::Once::new();
        NAMES_SENT.call_once(|| {
            for (id, name) in STAGE_NAMES.iter().enumerate() {
                victory_core::critpath::register_family(id as u16, name);
            }
        });
    }
    (begin, code)
}
