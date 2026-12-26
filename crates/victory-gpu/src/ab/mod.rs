//! The device side of an in-run A/B (`victory_core::ab`, `victory-soak --ab-variants` / `--ab-switches`):
//! variant pipelines of chosen shaders alternating by frame ([`variants`]), runtime switches
//! alternating in blocks ([`switches`]), and the run file the soak reads ([`presented`] writes it).
//!
//! With no `VICTORY_AB_*` variable every entry point is one load of [`config`]'s cell.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_core::ab::{self, Arm, Schedule, file::RunData};

pub(crate) mod switches;
pub(crate) mod variants;
pub(crate) mod frames;
pub(crate) mod interface;
mod list;
pub(crate) use list::{frame_now, frame_scope, list_reset, list_scope, scoped_frame};

/// How often the run file is rewritten.
const FLUSH: Duration = Duration::from_secs(3);

pub(crate) struct Config {
    out: PathBuf,
    pub(crate) variants: Option<variants::Plan>,
    switches: Option<Mutex<switches::Driver>>,
    switch_shape: (Vec<String>, u64, u64),
    flushed: Mutex<Instant>,
    writing: AtomicBool,
}

static CONFIG: OnceLock<Option<Config>> = OnceLock::new();

pub(crate) fn config() -> Option<&'static Config> {
    CONFIG.get_or_init(|| Config::from(|k| std::env::var(k).ok())).as_ref()
}

impl Config {
    fn from(get: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let set = |k: &str| get(k).filter(|v| !v.is_empty());
        let number = |k: &str, or: u64| set(k).and_then(|v| v.parse().ok()).unwrap_or(or);
        let out = PathBuf::from(set(ab::OUT_ENV)?);
        let arms = |k: &str| set(k).map(|v| ab::parse_arms(&v));
        let variants = arms(ab::VARIANTS_ENV).and_then(|a| {
            let hashes = set(ab::HASHES_ENV).unwrap_or_default();
            variants::Plan::new(a, &hashes, number(ab::VARIANT_BLOCK_ENV, ab::VARIANT_BLOCK))
                .map_err(|why| tracing::error!(%why, "in-run A/B: the variants are refused, none run"))
                .ok()
        });
        let block = number(ab::SWITCH_BLOCK_ENV, ab::SWITCH_BLOCK).max(2);
        let settle = number(ab::SWITCH_SETTLE_ENV, ab::SWITCH_SETTLE).min(block - 1);
        let mut shape = (Vec::new(), block, settle);
        let switches = arms(ab::SWITCHES_ENV).and_then(|a| {
            let made = a.and_then(|a| {
                let resolved = ab::live::parse_all(&a)?;
                Ok((a, resolved))
            });
            match made {
                Ok((a, resolved)) => {
                    shape.0 = a.iter().map(|arm: &Arm| ab::format_arm(arm)).collect();
                    let schedule = Schedule::new(resolved.len() + 1, block);
                    Some(Mutex::new(switches::Driver::new(resolved, schedule, settle)))
                }
                Err(why) => {
                    tracing::error!(%why, "in-run A/B: the switches are refused, none run");
                    None
                }
            }
        });
        if variants.is_none() && switches.is_none() {
            return None;
        }
        tracing::info!(out = %out.display(), "in-run A/B on");
        Some(Self { out, variants, switches, switch_shape: shape, flushed: Mutex::new(Instant::now()), writing: AtomicBool::new(false) })
    }

    fn data(&self) -> RunData {
        let mut d = RunData::default();
        if let Some(v) = &self.variants {
            v.fill(&mut d);
        }
        if let Some(s) = &self.switches {
            (d.switches, d.switch_block, d.settle) = self.switch_shape.clone();
            d.blocks = s.lock().blocks.clone();
        }
        d
    }
}

/// The title presented frame `number`: moves the switch schedule, and writes the run file now and then.
pub(crate) fn presented(number: u64) {
    let Some(c) = config() else {
        return;
    };
    frames::presented();
    if let Some(s) = &c.switches {
        s.lock().present(number, &mut switches::Now);
    }
    let due = {
        let mut last = c.flushed.lock();
        let due = last.elapsed() >= FLUSH;
        if due {
            *last = Instant::now();
        }
        due
    };
    if due && !c.writing.swap(true, Ordering::AcqRel) {
        // Formatting and writing are off the present thread.
        std::thread::spawn(move || {
            let text = c.data().to_text();
            let tmp = c.out.with_extension("tmp");
            if let Err(why) = std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, &c.out)) {
                tracing::warn!(%why, "in-run A/B: the run file was not written");
            }
            c.writing.store(false, Ordering::Release);
        });
    }
}
