//! Which stage timers also go to the critical-path trace (`VICTORY_CRIT_PATH`, `victory_core::critpath`).

use super::{STAGE_NAMES, Stage};

/// How a stage is written to the trace (`None`: not at all). Exact spans are the single big hooks (a submit, a
/// slot wait); the table stamps of a job are one apportioned burst. The inner stages of those (`stamp`,
/// `view_decode`...) are left out: they are inside a recorded one, and millions a run.
pub(super) fn mode(stage: Stage) -> Option<victory_core::critpath::StageMode> {
    use Stage::*;
    use victory_core::critpath::StageMode::{Burst, Exact};
    match stage {
        TableStamp => Some(Burst),
        Import | Texture | Publish | Submit | SubmitLock | SlotWait | Execute | TimelineWait | FenceBlock | PipeWait | Present
        | GpuDetile => Some(Exact),
        _ => None,
    }
}

/// The begin time of `stage`'s span, or 0 when it is not recorded (or the recorder is off).
#[inline]
pub(super) fn begin(stage: Stage) -> u64 {
    if mode(stage).is_none() {
        return 0;
    }
    let begin = match mode(stage) {
        Some(victory_core::critpath::StageMode::Exact) => victory_core::critpath::stage_begin_exact(),
        _ => victory_core::critpath::stage_begin(),
    };
    if begin != 0 {
        static NAMES_SENT: std::sync::Once = std::sync::Once::new();
        NAMES_SENT.call_once(|| {
            for (id, name) in STAGE_NAMES.iter().enumerate() {
                victory_core::critpath::register_family(id as u16, name);
            }
        });
    }
    begin
}
