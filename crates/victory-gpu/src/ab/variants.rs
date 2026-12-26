//! Variant pipelines of chosen shaders: each listed compute hash gets one pipeline per arm (a graphics
//! pipeline that holds a listed one: `pipeline::vulkan::ab_arm`), made from the
//! module in the arm's own SPIR-V folder (a warm put it there; nothing is translated here), and a bind picks
//! the arm of the frame being recorded. An arm whose pipeline is not there runs the base and is counted: a
//! dispatch or draw is never dropped for the A/B. Every pipeline is its own handle, so the GPU timestamps
//! (`gpu_time`) charge each interval to an arm with no tagging of their own.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use parking_lot::{Mutex, RwLock};
use victory_core::ab::{self, Arm, Schedule, file::Fallbacks, file::RunData};
use victory_vulkan::pipeline::Pipeline;
use victory_vulkan::stream::Command;

use crate::pipeline::Shader;

/// What a plan and its pipelines record.
pub(crate) struct Plan {
    pub(crate) arms: Vec<Arm>,
    hashes: Vec<String>,
    pub(crate) schedule: Schedule,
    slots: Mutex<Vec<Arc<dyn Reported>>>,
    handles: RwLock<HashMap<u64, (Arc<str>, usize)>>,
    samples: Mutex<BTreeMap<(Arc<str>, u64, usize), (f64, u64)>>,
    pub(super) frames: super::frames::Frames,
}

/// How an arm's pipeline came out.
pub(crate) enum Outcome<P> {
    Ready(P),
    Missing,
    Identical,
    /// By the driver or by [`super::interface`], and why.
    Refused(String),
}

/// What the run file says of a slot.
trait Reported: Send + Sync {
    fn key(&self) -> &str;
    fn name(&self) -> &str;
    fn fallbacks(&self, i: usize) -> Fallbacks;
    fn refusal(&self, i: usize) -> Option<&str>;
}

/// One listed hash, or one graphics pipeline that holds one: an outcome per arm after the base (unset = still
/// being made) and the fallbacks.
pub(crate) struct Slot<P = Arc<Pipeline>> {
    pub(crate) hash: Arc<str>,
    pub(crate) name: String,
    arms: Vec<OnceLock<Outcome<P>>>,
    fallbacks: Vec<[AtomicU64; 4]>,
}

impl<P> Slot<P> {
    pub(crate) fn new(hash: Arc<str>, name: String, arms: usize) -> Self {
        Self {
            hash,
            name,
            arms: (0..arms).map(|_| OnceLock::new()).collect(),
            fallbacks: (0..arms).map(|_| Default::default()).collect(),
        }
    }

    /// The pipeline of arm `arm` (0 = base), or `None` for the base, the fallback counted.
    pub(crate) fn pick(&self, arm: usize) -> Option<&P> {
        let i = arm.checked_sub(1)?;
        let why = match self.arms.get(i)?.get() {
            Some(Outcome::Ready(p)) => return Some(p),
            None => 0,
            Some(Outcome::Missing) => 1,
            Some(Outcome::Identical) => 2,
            Some(Outcome::Refused(_)) => 3,
        };
        self.fallbacks[i][why].fetch_add(1, Relaxed);
        None
    }

    /// Counts a bind of arm `arm` whose pipeline is not comparable with the base yet.
    pub(crate) fn not_yet(&self, arm: usize) {
        if let Some(f) = arm.checked_sub(1).and_then(|i| self.fallbacks.get(i)) {
            f[0].fetch_add(1, Relaxed);
        }
    }

    /// Whether arm `i` (from 0, after the base) has come out.
    pub(crate) fn decided(&self, i: usize) -> bool {
        self.arms[i].get().is_some()
    }

    pub(crate) fn decide(&self, i: usize, outcome: Outcome<P>) {
        let _ = self.arms[i].set(outcome);
    }
}

impl<P: Send + Sync> Reported for Slot<P> {
    fn key(&self) -> &str {
        &self.hash
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn refusal(&self, i: usize) -> Option<&str> {
        match self.arms[i].get() {
            Some(Outcome::Refused(why)) => Some(why),
            _ => None,
        }
    }

    fn fallbacks(&self, i: usize) -> Fallbacks {
        let n = |k: usize| self.fallbacks[i][k].load(Relaxed);
        let mut f = Fallbacks { pending: n(0), missing: n(1), identical: n(2), refused: n(3) };
        // Said even before the first bind of the arm: the report names an unwarmed hash.
        match self.arms[i].get() {
            Some(Outcome::Missing) => f.missing = f.missing.max(1),
            Some(Outcome::Identical) => f.identical = f.identical.max(1),
            Some(Outcome::Refused(_)) => f.refused = f.refused.max(1),
            _ => {}
        }
        f
    }
}

impl Slot {
    /// The bind command of the frame being recorded.
    pub(crate) fn command(&self, base: &Arc<Pipeline>) -> Command {
        let arm = plan().map_or(0, |p| p.schedule.arm(super::frame_now()));
        self.pick(arm).unwrap_or(base).bind_command()
    }
}

impl Plan {
    pub(crate) fn new(arms: Result<Vec<Arm>, String>, hashes: &str, block: u64) -> Result<Self, String> {
        let arms = arms?;
        ab::check_variants(&arms, victory_shaders::fast_cache::key_vars())?;
        let hashes: Vec<String> = hashes.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| h.len() >= 8).collect();
        if hashes.is_empty() {
            return Err(format!("{} names no shader hash (8 digits or more each)", ab::HASHES_ENV));
        }
        let schedule = Schedule::new(arms.len() + 1, block);
        Ok(Self { arms, hashes, schedule, slots: Default::default(), handles: Default::default(), samples: Default::default(), frames: Default::default() })
    }

    pub(crate) fn lists(&self, hash: &str) -> bool {
        self.hashes.iter().any(|h| hash.starts_with(h.as_str()))
    }

    /// `slot` is in the run file from here on.
    pub(crate) fn add<P: Send + Sync + 'static>(&self, slot: Arc<Slot<P>>) {
        self.slots.lock().push(slot);
    }

    /// Whether the intervals of pipeline `handle` are already charged to arm `arm` of `key`.
    pub(crate) fn tagged(&self, handle: u64, key: &Arc<str>, arm: usize) -> bool {
        self.handles.read().get(&handle).is_some_and(|(k, a)| Arc::ptr_eq(k, key) && *a == arm)
    }

    pub(crate) fn tag(&self, handle: u64, key: &Arc<str>, arm: usize) {
        self.handles.write().insert(handle, (Arc::clone(key), arm));
    }

    pub(crate) fn untag(&self, handle: u64) {
        self.handles.write().remove(&handle);
    }

    /// One GPU timestamp interval of the pipeline `handle`, in a buffer recorded in `frame`. Its arm was chosen
    /// at or shortly before that frame: the cycle is the one of the last frame up to it that had the arm.
    fn interval(&self, handle: u64, ms: f64, frame: u64) {
        let Some((hash, arm)) = self.handles.read().get(&handle).cloned() else {
            return;
        };
        let mut samples = self.samples.lock();
        let chosen = (frame.saturating_sub(self.schedule.cycle_frames())..=frame).rev().find(|f| self.schedule.arm(*f) == arm);
        let at = samples.entry((hash, self.schedule.cycle(chosen.unwrap_or(frame)), arm)).or_default();
        at.0 += ms;
        at.1 += 1;
    }

    pub(crate) fn fill(&self, d: &mut RunData) {
        d.variants = self.arms.iter().map(|a| ab::format_arm(a)).collect();
        d.variant_block = self.schedule.block;
        for slot in self.slots.lock().iter() {
            d.hashes.insert(slot.key().to_owned(), slot.name().to_owned());
            for i in 0..self.arms.len() {
                let f = slot.fallbacks(i);
                if f != Fallbacks::default() {
                    d.fallbacks.insert((slot.key().to_owned(), i + 1), f);
                }
                if let Some(why) = slot.refusal(i) {
                    d.refusals.insert((slot.key().to_owned(), i + 1), why.to_owned());
                }
            }
        }
        for ((hash, cycle, arm), v) in self.samples.lock().iter() {
            d.samples.insert((hash.to_string(), *cycle, *arm), *v);
        }
        d.frames = self.frames.sums();
    }
}

pub(crate) fn plan() -> Option<&'static Plan> {
    super::config()?.variants.as_ref()
}

/// Whether timestamp intervals are wanted at all.
pub(crate) fn on() -> bool {
    plan().is_some()
}

/// Pipeline `handle` is a new one: what an earlier pipeline of that handle was charged to is over.
pub(crate) fn forget(handle: u64) {
    if let Some(p) = plan() {
        p.untag(handle);
    }
}

pub(crate) fn interval(handle: u64, ms: f64, frame: u64) {
    if let Some(p) = plan() {
        p.interval(handle, ms, frame);
    }
}

/// The pipelines of every arm: they keep their own timestamp marks (`VICTORY_GPU_TS_HOT`).
pub(crate) fn handles() -> Vec<u64> {
    plan().map_or_else(Vec::new, |p| p.handles.read().keys().copied().collect())
}

/// The base pipeline of the compute shader of `shaders` was made: starts the arms of a listed one on a
/// worker and answers the slot its binds pick from.
pub(crate) fn base_made(shaders: &[Arc<Shader>], base: &Arc<Pipeline>) -> Option<Arc<Slot>> {
    let plan = plan()?;
    let shader = shaders.iter().find(|s| s.stage == "compute")?;
    let hash: Arc<str> = shader.hash().into();
    if !plan.lists(&hash) {
        return None;
    }
    let name = victory_shaders::names::label(&hash);
    let slot = Arc::new(Slot::new(Arc::clone(&hash), name.clone(), plan.arms.len()));
    plan.add(Arc::clone(&slot));
    plan.tag(raw(base), &hash, 0);
    let (job_slot, shaders) = (Arc::clone(&slot), shaders.to_vec());
    let job = move || make_arms(plan, &job_slot, &shaders);
    if crate::pipeline::async_make::enabled() {
        crate::pipeline::async_make::submit_with_binds(crate::pipeline::async_make::Lane::BigCompute, usize::MAX >> 1, Arc::default(), Box::new(job));
    } else {
        std::thread::spawn(job);
    }
    Some(slot)
}

fn raw(p: &Pipeline) -> u64 {
    victory_vulkan::stream::handles::pipeline_raw(p.handle())
}

fn make_arms(plan: &'static Plan, slot: &Slot, shaders: &[Arc<Shader>]) {
    let base = victory_shaders::fast_cache::load_spirv(&slot.hash).map(|e| e.spirv);
    for (i, arm) in plan.arms.iter().enumerate() {
        let entry = victory_shaders::variant_cache::dir_with(arm).and_then(|dir| victory_shaders::variant_cache::load(&dir, &slot.hash));
        let outcome = match entry {
            None => Outcome::Missing,
            Some(e) if Some(&e.spirv) == base.as_ref() => Outcome::Identical,
            Some(e) => match crate::pipeline::compute::variant_pipeline(shaders, &slot.hash, &e.spirv) {
                Ok(pipeline) => {
                    let handle = raw(&pipeline);
                    crate::frame_dump::label_pipeline(handle, format!("compute:{} [ab v{}]", slot.name, i + 1));
                    // After the label, which forgets the handle.
                    plan.tag(handle, &slot.hash, i + 1);
                    Outcome::Ready(Arc::new(pipeline))
                }
                Err(why) => {
                    tracing::warn!(hash = %slot.hash, arm = i + 1, %why, "in-run A/B: a variant pipeline was refused");
                    Outcome::Refused(why.to_string())
                }
            },
        };
        slot.decide(i, outcome);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_variant_that_is_not_there_falls_back_to_the_base_and_is_counted() {
        let slot: Slot<u32> = Slot::new("ab12cd34".into(), "CS_X".into(), 2);
        assert_eq!(slot.pick(0), None, "the base arm is the base pipeline");
        assert_eq!(slot.pick(1), None);
        assert!(slot.arms[0].set(Outcome::Ready(7)).is_ok());
        assert!(slot.arms[1].set(Outcome::Missing).is_ok());
        assert_eq!(slot.pick(1), Some(&7));
        assert_eq!(slot.pick(2), None);
        assert_eq!(slot.pick(2), None);
        assert_eq!(slot.fallbacks(0), Fallbacks { pending: 1, ..Default::default() });
        assert_eq!(slot.fallbacks(1), Fallbacks { missing: 2, ..Default::default() });
    }

    #[test]
    fn an_interval_is_charged_to_the_arm_of_its_pipeline_and_the_cycle_of_its_frame() {
        let arm = vec![vec![("VICTORY_GVN_ROOT".to_owned(), "0".to_owned())]];
        let plan = Plan::new(Ok(arm), "ab12cd34", 1).unwrap();
        plan.handles.write().insert(10, ("ab12cd34ff".into(), 0));
        plan.handles.write().insert(11, ("ab12cd34ff".into(), 1));
        for (frame, handle) in [(0u64, 10u64), (1, 11), (2, 11), (3, 10), (4, 10), (5, 99), (3, 11)] {
            plan.interval(handle, 1.0, frame);
        }
        let mut d = RunData::default();
        plan.fill(&mut d);
        let got: Vec<_> = d.samples.iter().map(|((_, c, a), (ms, n))| (*c, *a, *ms, *n)).collect();
        assert_eq!(got, [(0, 0, 2.0, 2), (0, 1, 3.0, 3), (1, 0, 1.0, 1)], "the last one was recorded late: cycle 0 still");
        assert!(Plan::new(Ok(vec![vec![("VICTORY_BIND_FACTS".to_owned(), "0".to_owned())]]), "ab12cd34", 1).is_err(), "not keyed");
        assert!(Plan::new(Ok(vec![vec![("VICTORY_GVN_ROOT".to_owned(), "0".to_owned())]]), "", 1).is_err());
    }
}
