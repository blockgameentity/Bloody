//! A census of the texture slots stamped while a frame dump is on: for each
//! `(view_dxgi, image format, fetch path)` how many slots took it. Names which formats go to
//! the float path (`float`), the raw integer path (`uint`) or the stencil plane (`stencil`), so
//! a lit target built from the wrong path is found from the dump alone.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

static ON: AtomicBool = AtomicBool::new(false);
static CENSUS: Mutex<BTreeMap<(u32, i32, &'static str), u64>> = Mutex::new(BTreeMap::new());

/// Turned on by the frame dump (`VICTORY_FRAME_DUMP` / `VICTORY_PASS_TARGETS`).
pub(crate) fn enable() {
    ON.store(true, Ordering::Relaxed);
}

/// One stamped slot: the SRV/UAV's DXGI format (0 = the image's own), the image's Vulkan format
/// (raw, -1 = unknown) and the path the stamp chose.
pub(super) fn note(view_dxgi: u32, image_format: Option<i32>, path: &'static str) {
    if ON.load(Ordering::Relaxed) {
        *CENSUS.lock().entry((view_dxgi, image_format.unwrap_or(-1), path)).or_default() += 1;
    }
}

/// The census as report lines (`stamp census: view_dxgi=43 image_fmt=99 path=uint n=12`).
pub(crate) fn lines() -> String {
    let c = CENSUS.lock();
    let mut out = String::new();
    for ((view, fmt, path), n) in c.iter() {
        out.push_str(&format!("stamp census: view_dxgi={view} image_fmt={fmt} path={path} n={n}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn counts_by_view_format_and_path() {
        let _serial = crate::test_serial::lock();
        super::enable();
        super::note(43, Some(99), "uint");
        super::note(43, Some(99), "uint");
        super::note(0, None, "float");
        let l = super::lines();
        assert!(l.contains("view_dxgi=43 image_fmt=99 path=uint n=2"), "{l}");
        assert!(l.contains("view_dxgi=0 image_fmt=-1 path=float n=1"), "{l}");
    }
}
