//! What `scripts/gpu` tells the soak about the GPU lock it waited for.
//!
//! The wait happens before the soak exists, so no `--for`/`--stall`/`--max-wall`
//! clock includes it; this only makes it visible in the report
//! (`gpu lock: waited N s (holder: ...)`).

/// The lock wait, when the run came through `scripts/gpu`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuLock {
    pub waited_s: f64,
    pub holder: String,
}

impl GpuLock {
    pub fn from_env() -> Option<Self> {
        Self::parse(
            std::env::var("VICTORY_GPU_LOCK_WAITED_S").ok().as_deref(),
            std::env::var("VICTORY_GPU_LOCK_HOLDER").ok().as_deref(),
        )
    }

    pub fn parse(waited: Option<&str>, holder: Option<&str>) -> Option<Self> {
        let waited_s: f64 = waited?.trim().parse().ok()?;
        let holder = holder.map(str::trim).filter(|h| !h.is_empty()).unwrap_or("none: the lock was free");
        Some(Self { waited_s, holder: holder.to_owned() })
    }

    pub fn line(&self) -> String {
        format!("gpu lock      waited {} s (holder: {})", self.waited_s, self.holder)
    }

    pub fn json(&self) -> String {
        format!("{{\"waited_s\":{},\"holder\":\"{}\"}}", self.waited_s, crate::blocker_parse::esc(&self.holder))
    }
}

/// The line for the report: unknown when the run did not come through `scripts/gpu`.
pub fn line_or_unknown(lock: Option<&GpuLock>) -> String {
    lock.map_or_else(
        || "gpu lock      not taken through scripts/gpu (no wait recorded)".to_owned(),
        GpuLock::line,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wait_and_the_holder_are_reported() {
        let l = GpuLock::parse(Some("812"), Some("4242 2026-12-09T20:00:00 /w: soak --for 150")).unwrap();
        assert_eq!(l.line(), "gpu lock      waited 812 s (holder: 4242 2026-12-09T20:00:00 /w: soak --for 150)");
        let free = GpuLock::parse(Some("0"), Some("")).unwrap();
        assert!(free.line().contains("waited 0 s (holder: none: the lock was free)"));
        assert_eq!(GpuLock::parse(None, None), None);
        assert!(line_or_unknown(None).contains("not taken through scripts/gpu"));
        assert!(free.json().contains("\"waited_s\":0"));
    }
}
