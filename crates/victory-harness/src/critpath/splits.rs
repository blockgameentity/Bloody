//! Each frame's critical path in four numbers, for readers that compare frames (`inrun_report`, `scene`).

use std::collections::HashMap;

use super::walk::{Cat, FramePath, Walker};
use super::{Analysis, MAX_FRAME_NS};

/// One frame of the critical path, ms: `[title, hooks, gpu wait, other]`. They add up to the frame's length.
pub type Split = [f64; 4];

pub fn split_of(f: &FramePath) -> Split {
    let mut split = Split::default();
    for ((_, cat), ns) in &f.by {
        let k = match cat {
            Cat::Title | Cat::Hle(_) => 0,
            Cat::Hook(_) => 1,
            Cat::GpuWait | Cat::GpuBusy | Cat::GpuIdle => 2,
            _ => 3,
        };
        split[k] += *ns as f64 / 1e6;
    }
    split
}

impl Analysis {
    /// The split of every frame presented after `from` (trace ns), by frame number. Frames the analysis holds are not
    /// walked again; the others are walked one at a time and only their split is kept.
    pub fn splits(&self, gpu_busy: &[(u64, u64)], from: u64) -> HashMap<u64, Split> {
        let mut out: HashMap<u64, Split> = self.frames.iter().map(|f| (f.frame, split_of(f))).collect();
        let walker = Walker { model: &self.model, gpu_busy, gpu_wait_families: &self.gpu_wait_families, hle_families: &self.hle_families };
        for w in self.model.presents.windows(2) {
            let ((start, _, _), (end, frame, thread)) = (w[0], w[1]);
            if end > from && end - start <= MAX_FRAME_NS && !out.contains_key(&frame) {
                out.insert(frame, split_of(&walker.frame(frame, thread, end, start)));
            }
        }
        out
    }
}
