//! Optional evidence from issued commands. A bind does not prove a pixel was
//! written. Keep attachment, clear and transfer observations separate from
//! storage descriptor history. Raw handles can be recycled, so age them out.
use parking_lot::Mutex;
use std::{collections::HashMap, fmt::Write, sync::LazyLock};
use victory_vulkan::stream::{Command, Stream, handles};

static ENABLED: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("VICTORY_GPU_WRITER_WATCH").is_some_and(|s| s == "1"));
static HISTORY: LazyLock<Mutex<History>> = LazyLock::new(Default::default);

#[derive(Default)]
struct History {
    frame: u64,
    images: HashMap<u64, [Option<u64>; 3]>,
}

impl History {
    fn advance(&mut self, frame: u64) {
        if frame <= self.frame {
            return;
        }
        self.frame = frame;
        self.images.retain(|_, times| {
            for t in times.iter_mut() {
                if t.is_some_and(|f| frame.saturating_sub(f) > 3) {
                    *t = None;
                }
            }
            times.iter().any(Option::is_some)
        });
    }

    fn note(&mut self, raw: u64, kind: usize) {
        self.images.entry(raw).or_default()[kind] = Some(self.frame);
    }

    fn describe(&self, raw: u64, out: &mut String) {
        let times = self.images.get(&raw).copied().unwrap_or_default();
        let _ = write!(out, " issued_through={}", self.frame);
        for (name, time) in ["attachment", "clear", "copy_dst"].into_iter().zip(times) {
            if let Some(frame) = time {
                let _ = write!(out, " {name}_frame={frame}");
            }
        }
    }
}

pub(super) fn issued(streams: &[Stream]) {
    if !*ENABLED {
        return;
    }
    let mut history = HISTORY.lock();
    history.advance(crate::frame::current());
    for cmd in streams.iter().flat_map(|s| s.commands()) {
        match cmd {
            Command::BeginTarget { color, depth, .. } => {
                for (image, _, _) in color.iter().chain(depth.iter()) {
                    history.note(handles::image_raw(*image), 0);
                }
            }
            Command::ClearTarget { image, .. } | Command::ClearColorImage { image, .. } => {
                history.note(handles::image_raw(*image), 1);
            }
            Command::CopyImage { to, .. } | Command::CopyBufferToImage { image: to, .. } => {
                history.note(handles::image_raw(*to), 2);
            }
            Command::CopyImageRegion(region) => history.note(handles::image_raw(region.to), 2),
            _ => {}
        }
    }
}

pub(super) fn describe(raw: u64, out: &mut String) {
    if *ENABLED {
        HISTORY.lock().describe(raw, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evidence_expires_independently_per_operation_and_image() {
        let mut h = History::default();
        h.advance(10);
        h.note(11, 0);
        h.note(12, 1);
        h.advance(11);
        h.note(11, 2);
        let mut s = String::new();
        h.describe(11, &mut s);
        assert_eq!(
            s,
            " issued_through=11 attachment_frame=10 copy_dst_frame=11"
        );
        h.advance(14);
        assert!(!h.images.contains_key(&12));
        assert_eq!(h.images[&11], [None, None, Some(11)]);
        h.advance(15);
        assert!(h.images.is_empty());
    }
}
