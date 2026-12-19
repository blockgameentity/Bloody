//! `VICTORY_DUMP_VIEWS=top[:N]`: the `[VIEWS]` blocks of the N (default 40) busiest GPU pipelines of the
//! last `GPU time by pipeline` window (`VICTORY_GPU_TIMESTAMPS=1`), so a frame dump taken at a fixed time
//! (`--dump-at`) names the views of exactly the kernels the perf table ranks, without listing hashes
//! from an earlier run. The set is replaced every time a window is logged; before the first window
//! nothing matches (a dump at 55 s or later has had many). Combine with hashes: `top:20,CS_X`.

use parking_lot::RwLock;
use rustc_hash::FxHashSet;

/// Pipelines the latest window ranked, as the dump labels them (`compute:<hash>(<name>)`, ...).
static TOP: RwLock<Option<FxHashSet<String>>> = RwLock::new(None);

/// `top` -> 40, `top:12` -> 12, anything else `None`.
pub(super) fn parse_token(token: &str) -> Option<usize> {
    match token.strip_prefix("top")? {
        "" => Some(40),
        rest => rest.strip_prefix(':')?.parse().ok().filter(|&n| n > 0),
    }
}

/// How many of the busiest pipelines a spec asks for (the largest `top` token), if any.
pub(crate) fn want(spec: &[String]) -> Option<usize> {
    spec.iter().filter_map(|t| parse_token(t)).max()
}

/// The window just logged ranked `labels` (busiest first); keep the first `n`.
pub(crate) fn publish(labels: impl IntoIterator<Item = String>, n: usize) {
    *TOP.write() = Some(labels.into_iter().take(n).collect());
}

/// Whether `label` is one of the published pipelines.
pub(super) fn contains(label: &str) -> bool {
    TOP.read().as_ref().is_some_and(|s| s.contains(label))
}

/// The count asked for by the current `VICTORY_DUMP_VIEWS`, for `gpu_time` (`None`: not asked).
pub(crate) fn asked() -> Option<usize> {
    super::views::spec_tokens().and_then(want)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_parse() {
        assert_eq!(parse_token("top"), Some(40));
        assert_eq!(parse_token("top:7"), Some(7));
        assert_eq!(parse_token("top:0"), None);
        assert_eq!(parse_token("top:x"), None);
        assert_eq!(parse_token("topless"), None);
        assert_eq!(parse_token("CS_X"), None);
        assert_eq!(want(&["CS_X".into(), "top:3".into(), "top:9".into()]), Some(9));
        assert_eq!(want(&["all-named".into()]), None);
    }

    #[test]
    fn the_latest_window_replaces_the_set_and_is_cut_to_n() {
        let labels = ["compute:aaaaaaaaaaaaaaaa(A)", "compute:bbbbbbbbbbbbbbbb(B)", "compute:cccccccccccccccc(C)"];
        publish(labels.iter().map(|s| s.to_string()), 2);
        assert!(contains(labels[0]) && contains(labels[1]));
        assert!(!contains(labels[2]), "only the top 2");
        publish([labels[2].to_string()], 40);
        assert!(contains(labels[2]) && !contains(labels[0]), "replaced, not merged");
    }
}
