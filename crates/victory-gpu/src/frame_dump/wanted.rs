//! Whether the per-pass target metadata is recorded (and so whether a dump can write
//! `passes.md` and the `pass-*.png` files).
//!
//! `VICTORY_PASS_TARGETS=1` asks for it; `VICTORY_DUMP_AT` implies it (the soak's `--dump-at`
//! sets both, but w91/w93 were started with `VICTORY_DUMP_AT=t:64,...` in the environment
//! alone, so `last_pass_metas()` stayed empty and every `at-<s>/` held only `shown.png`).

/// `VICTORY_PASS_TARGETS` truthy, or any `VICTORY_DUMP_AT` value (`t:..`, `settled`, `world`).
pub(crate) fn from_env_values(pass_targets: Option<&str>, dump_at: Option<&str>) -> bool {
    pass_targets.is_some_and(|v| !v.is_empty() && v != "0") || dump_at.is_some_and(|v| !v.is_empty())
}

/// Whether this process records pass targets (read once).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let get = |k: &str| std::env::var(k).ok();
        from_env_values(get("VICTORY_PASS_TARGETS").as_deref(), get("VICTORY_DUMP_AT").as_deref())
    })
}

#[cfg(test)]
mod tests {
    use super::from_env_values as wanted;

    #[test]
    fn dump_at_alone_implies_pass_targets() {
        // w93-cpuopt-dump: env VICTORY_DUMP_AT=t:64,72,80,86,90, no VICTORY_PASS_TARGETS.
        assert!(wanted(None, Some("t:64,72,80,86,90")));
        assert!(wanted(None, Some("settled")));
        assert!(wanted(None, Some("world")));
        assert!(wanted(Some("0"), Some("t:75")));
    }

    #[test]
    fn plain_runs_and_explicit_switches() {
        assert!(!wanted(None, None));
        assert!(!wanted(Some(""), Some("")));
        assert!(!wanted(Some("0"), None));
        assert!(wanted(Some("1"), None));
    }
}
