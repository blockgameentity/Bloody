//! Blood AVX2 register-window adapter for `frame_graph::elide::plan_with_clamp`.
//!
//! Eliminates `SmallVec::remove(0)` shifts and keeps the entire 8-slot sliding
//! window in YMM registers when `ev.len() >= 64`.

use std::cell::RefCell;

use victory_blood::barrier_plan as blood;

use super::elide::Event;
use super::stages::ALL_MODELLED;

#[derive(Default)]
struct ElideScratch {
    kinds: Vec<u8>,
    ss: Vec<u64>,
    ds: Vec<u64>,
    sa: Vec<u64>,
    da: Vec<u64>,
    es: Vec<u64>,
    ed: Vec<u64>,
}

thread_local! {
    static SCRATCH: RefCell<ElideScratch> = RefCell::new(ElideScratch::default());
}

/// Runs the forward + backward sliding-window scan of `elide::plan_with_clamp`
/// in Blood when enabled and `ev.len() >= 64`.
/// Returns `Some((judged, by_later, drop_count))` on success, `None` to fall back.
pub(super) fn scan(
    ev: &[Event],
    max_win: usize,
    flags: &mut [u8],
) -> Option<(usize, usize, usize)> {
    let n = ev.len();
    if n < 64 || flags.len() < n || !crate::command::barrier_plan_blood::enabled() {
        return None;
    }
    SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.kinds.clear();
        s.ss.clear();
        s.ds.clear();
        s.sa.clear();
        s.da.clear();
        s.es.clear();
        s.ed.clear();
        s.kinds.reserve(n);
        s.ss.reserve(n);
        s.ds.reserve(n);
        s.sa.reserve(n);
        s.da.reserve(n);
        s.es.reserve(n);
        s.ed.reserve(n);
        for e in ev {
            match *e {
                Event::Work(st) => {
                    s.kinds.push(blood::EV_WORK);
                    s.ss.push(0); s.ds.push(0); s.sa.push(0); s.da.push(0);
                    s.es.push(st.as_raw()); s.ed.push(0);
                }
                Event::Edge(st) => {
                    s.kinds.push(blood::EV_EDGE);
                    s.ss.push(0); s.ds.push(0); s.sa.push(0); s.da.push(0);
                    s.es.push(st.as_raw()); s.ed.push(0);
                }
                Event::Dep { src_exec, dst_exec, title } => {
                    s.kinds.push(if title { blood::EV_DEP_TITLE } else { blood::EV_DEP_NONTITLE });
                    s.ss.push(0); s.ds.push(0); s.sa.push(0); s.da.push(0);
                    s.es.push(src_exec.as_raw()); s.ed.push(dst_exec.as_raw());
                }
                Event::Global { scope, exec, must_keep, .. } => {
                    s.kinds.push(blood::EV_GLOBAL | if must_keep { blood::EV_MUST_KEEP } else { 0 });
                    if let (Some(sc), Some((se, de))) = (scope, exec) {
                        s.ss.push(sc.src_stage.as_raw());
                        s.ds.push(sc.dst_stage.as_raw());
                        s.sa.push(sc.src_access.as_raw());
                        s.da.push(sc.dst_access.as_raw());
                        s.es.push(se.as_raw());
                        s.ed.push(de.as_raw());
                    } else {
                        s.ss.push(0); s.ds.push(0); s.sa.push(0); s.da.push(0);
                        s.es.push(blood::UNMODELLED);
                        s.ed.push(blood::UNMODELLED);
                    }
                }
                Event::SameLayoutImage { scope, exec: (se, de), must_keep, .. } => {
                    s.kinds.push(blood::EV_SAME_IMG | if must_keep { blood::EV_MUST_KEEP } else { 0 });
                    s.ss.push(scope.src_stage.as_raw());
                    s.ds.push(scope.dst_stage.as_raw());
                    s.sa.push(scope.src_access.as_raw());
                    s.da.push(scope.dst_access.as_raw());
                    s.es.push(se.as_raw());
                    s.ed.push(de.as_raw());
                }
                Event::Forget(title) => {
                    s.kinds.push(if title { blood::EV_FORGET_TITLE } else { blood::EV_FORGET_NON });
                    s.ss.push(0); s.ds.push(0); s.sa.push(0); s.da.push(0);
                    let all = if title { ALL_MODELLED.as_raw() } else { 0 };
                    s.es.push(all); s.ed.push(all);
                }
            }
        }
        let ElideScratch { kinds, ss, ds, sa, da, es, ed } = &*s;
        blood::elide_scan(kinds, ss, ds, sa, da, es, ed, n, max_win, flags)
    })
}
