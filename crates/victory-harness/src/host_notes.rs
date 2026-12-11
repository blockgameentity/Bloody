//! What a run on this host *asked for* and cannot get, said in `report.txt` (`not on Windows ...`,
//! `host_notes` in `report.json`) instead of a silent zero. Empty on Linux: everything the soak
//! knows is there.

use crate::cli::Options;

/// The lines for the options of this run, each starting with the host name (`Windows: ...`).
pub fn lines(options: &Options) -> Vec<String> {
    if !cfg!(windows) {
        return Vec::new();
    }
    let mut out = vec![
        // Always true there, whatever was asked: a reader of a stall report needs to know.
        "Windows: per-thread kernel wait channels (/proc wchan), SIGUSR2 in-process stack dumps and ptrace: the stall report carries the host-side suspend-and-scan stacks instead".to_owned(),
        // The child's own smaps sampler is Linux-only, so `footprint` has no owners to split.
        "Windows: host memory by owner (`footprint`, smaps classes memfd/anon/mimalloc/files): the child's smaps sampler is Linux-only; rss/pss lines above are working-set figures".to_owned(),
    ];
    if !options.idle_probe.is_empty() {
        out.push("Windows: --idle-probe (clear_refs + smaps `Referenced`): QueryWorkingSet has no per-page reference aging, so no idle-memory figures are produced".to_owned());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_has_nothing_to_say_and_windows_names_what_it_lacks() {
        let argv = ["--idle-probe", "5", "--", "child"].map(std::ffi::OsString::from);
        let o = crate::cli::parse(argv.into_iter()).unwrap();
        let l = lines(&o);
        if cfg!(windows) {
            assert!(l.iter().any(|n| n.contains("--idle-probe")), "{l:?}");
            assert!(l.iter().all(|n| n.starts_with("Windows: ")), "{l:?}");
        } else {
            assert!(l.is_empty());
        }
    }
}
