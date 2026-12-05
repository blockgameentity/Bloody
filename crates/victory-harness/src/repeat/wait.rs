//! Reads a run's tail for GPU timeline waits: the freeze a fault is often
//! downstream of (`--repeat` prints it beside the run).

use std::collections::VecDeque;

use crate::report::strip_ansi;

/// How many times a run's tail says the GPU queue never completed work, and
/// its worst sampled wait (the `wanted`/`at`/`waited_ms` line).
pub(crate) fn timeline_waits(tail: &VecDeque<String>) -> (u64, u64, String) {
    let (mut n, mut worst_ms, mut worst) = (0u64, 0u64, String::new());
    for line in tail {
        // The child's fields are ANSI-coloured per segment (`waited_ms`, `=`
        // and the number are separate), so the parse runs on the plain text:
        // splitting the raw line on `waited_ms=` finds nothing and every
        // worst wait reads 0 ms.
        let plain = strip_ansi(line);
        let Some(rest) = plain.split("still waiting for a timeline value").nth(1) else {
            continue;
        };
        n += 1;
        let ms = rest
            .split("waited_ms=")
            .nth(1)
            .and_then(|s| s.split_whitespace().next())
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        if ms >= worst_ms {
            worst_ms = ms;
            worst = plain.trim().to_owned();
        }
    }
    (n, worst_ms, worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A freeze's signature in a tail: the same value sampled twice, and the
    /// summary names the worst wait.
    #[test]
    fn a_stuck_timeline_is_read_out_of_the_tail() {
        let tail: VecDeque<String> = [
            "INFO something else",
            "WARN victory_gpu::record::shared: still waiting for a timeline value wanted=82 at=81 waited_ms=2000 submission=\"draw(3x1@0)\"",
            "WARN victory_gpu::record::shared: still waiting for a timeline value wanted=82 at=81 waited_ms=30000 submission=\"\"",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let (n, ms, worst) = timeline_waits(&tail);
        assert_eq!(n, 2);
        assert_eq!(ms, 30000);
        assert!(worst.contains("wanted=82 at=81"), "{worst}");
    }

    /// The child's fields are ANSI-coloured, and the wait still reads out.
    #[test]
    fn an_ansi_coloured_wait_still_reads_its_time() {
        let line = "WARN \u{1b}[2mstill waiting for a timeline value\u{1b}[0m \
                    \u{1b}[2mwanted\u{1b}[0m\u{1b}[2m=\u{1b}[0m\u{1b}[2m82\u{1b}[0m \
                    \u{1b}[2mwaited_ms\u{1b}[0m\u{1b}[2m=\u{1b}[0m\u{1b}[2m30000\u{1b}[0m";
        let tail: VecDeque<String> = [line].iter().map(|s| (*s).to_owned()).collect();
        let (n, ms, worst) = timeline_waits(&tail);
        assert_eq!(n, 1);
        assert_eq!(ms, 30000, "the time is read out of the coloured line");
        assert!(
            !worst.contains('\u{1b}'),
            "and the summary is plain text: {worst}"
        );
    }

    /// A wait that resolved is not a freeze.
    #[test]
    fn a_wait_that_resolved_is_not_counted() {
        let tail: VecDeque<String> = ["WARN victory_gpu::record::shared: the queue reached the value it was waiting for wanted=41 after_ms=4120"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(timeline_waits(&tail).0, 0);
    }
}
