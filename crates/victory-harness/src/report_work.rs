//! The `work` lines: whether every draw and dispatch the title asked for was run, and if not, whether a switch left it out (harmless:
//! ray tracing off, no BVH builder, movies skipped) or it was **lost**. Read from the child's `work.*` / `taint.*` counters and the
//! recorder's `gpu-stats` (`victory-gpu/src/work_books.rs`). No section for a child that has no `work.*` counters.

use crate::report_counters::Counters;
use crate::report_gpu::GpuStats;

/// Programs named in the policy line.
const NAMED: usize = 6;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// `(asked, issued)`.
    pub draws: (u64, u64),
    pub dispatches: (u64, u64),
    pub policy_dispatches: u64,
    /// `DispatchX` calls in thread dimensions (never recorded) of programs left out by policy.
    pub policy_dispatch_x: u64,
    pub movie_binds: u64,
    pub movie_draws: u64,
    pub policy_draws: u64,
    pub has_movie_draws: bool,
    /// `(class.hash, binds)`, the most bound first.
    pub programs: Vec<(String, u64)>,
    pub program_count: u64,
    /// What was lost, by cause; only causes that happened.
    pub lost: Vec<(&'static str, u64)>,
    /// The first binds whose draws were lost, `<programs>.<w>x<h>.f<frame>.<once|again>` and the draws: those not made again first.
    pub lost_draws: Vec<(String, u64)>,
    /// Whether draws without a pipeline were counted at all (`VICTORY_GPU_TIMESTAMPS` on).
    pub draws_watched: bool,
}

impl Work {
    pub fn from(c: &Counters, gpu: Option<&GpuStats>) -> Option<Work> {
        if !c.fields.iter().any(|(n, _)| n == "work.asked.draws") {
            return None;
        }
        let has = |name: &str| c.fields.iter().any(|(n, _)| n == name);
        let w = |n: &str| c.get(&format!("work.{n}"));
        let g = |n: &str| gpu.map_or(0, |g| g.get(n));
        let dropped = c.get("taint.dropped_dispatches");
        let by_policy = c.get("taint.dropped_by_policy");
        let non_policy_dispatches = if has("taint.dropped_non_policy") {
            c.get("taint.dropped_non_policy")
        } else {
            dropped.saturating_sub(by_policy)
        };
        let movie_binds = w("movie_binds");
        let has_movie_draws = has("work.movie_draws");
        let movie_draws = w("movie_draws");
        let policy_draws = w("policy_draws");
        // Prefer exact draw-site counts when present; fall back to the old bind count for older runs.
        let skipped_draws = if has_movie_draws {
            movie_draws.saturating_add(policy_draws)
        } else {
            movie_binds
        };
        let lost = [
            ("draws without a pipeline", g("null_interval.dropped_draw").saturating_sub(skipped_draws)),
            ("dispatches without a pipeline", non_policy_dispatches),
            ("dispatches skipped for a lost producer", c.get("taint.cascaded_dispatches")),
            ("indirect calls skipped for a lost producer", c.get("taint.skipped_indirect")),
            ("indirect draws with bad arguments", g("indirect.zeroed_draw") + g("indirect.zeroed_mesh")),
            ("indirect dispatches with bad arguments", g("indirect.zeroed_dispatch")),
            ("indirect calls not recorded", w("indirect_refused")),
            ("DispatchX in thread dimensions", w("thread_dims_live")),
        ];
        let mut lost_draws: Vec<(String, u64)> =
            c.fields.iter().filter_map(|(n, v)| Some((n.strip_prefix("lost_draw.at.")?.to_owned(), *v))).collect();
        lost_draws.sort_by_key(|(n, _)| !n.ends_with(".once"));
        Some(Work {
            draws: (w("asked.draws"), w("issued.draws")),
            dispatches: (w("asked.dispatches"), w("issued.dispatches")),
            policy_dispatches: by_policy,
            policy_dispatch_x: w("thread_dims").saturating_sub(w("thread_dims_live")),
            movie_binds,
            movie_draws,
            policy_draws,
            has_movie_draws,
            programs: c.fields.iter().filter_map(|(n, v)| Some((n.strip_prefix("work.policy.")?.to_owned(), *v))).collect(),
            program_count: w("policy_programs"),
            lost: lost.into_iter().filter(|(_, n)| *n != 0).collect(),
            lost_draws,
            draws_watched: gpu.is_some_and(|g| g.get("null_interval.opened") != 0),
        })
    }

    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![format!(
            "work          asked {} draws, {} dispatches; the card was asked to run {} and {}",
            self.draws.0, self.dispatches.0, self.draws.1, self.dispatches.1
        )];
        let gfx_policy = if self.has_movie_draws {
            if self.policy_draws != 0 {
                format!("{} movie draws, {} policy draws ({} movie binds)", self.movie_draws, self.policy_draws, self.movie_binds)
            } else {
                format!("{} movie draws ({} movie binds)", self.movie_draws, self.movie_binds)
            }
        } else {
            format!("{} movie binds", self.movie_binds)
        };
        let mut policy = format!(
            "  left out by a switch (harmless): {} dispatches, {} DispatchX, {gfx_policy}",
            self.policy_dispatches, self.policy_dispatch_x
        );
        if !self.programs.is_empty() {
            let named: Vec<String> = self.programs.iter().take(NAMED).map(|(n, v)| format!("{n} {v}")).collect();
            policy += &format!("; binds of {} programs: {}", self.program_count, named.join(", "));
        }
        out.push(policy);
        let mut lost = if self.lost.is_empty() {
            "  LOST          none".to_owned()
        } else {
            let each: Vec<String> = self.lost.iter().map(|(what, n)| format!("{n} {what}")).collect();
            format!("  LOST          {}", each.join(", "))
        };
        if !self.draws_watched {
            lost += " (draws without a pipeline not counted: needs VICTORY_GPU_TIMESTAMPS)";
        }
        out.push(lost);
        if !self.lost_draws.is_empty() {
            let named: Vec<String> = self.lost_draws.iter().take(NAMED).map(|(n, v)| format!("{n} {v}")).collect();
            let more = self.lost_draws.len().saturating_sub(NAMED);
            let more = if more == 0 { String::new() } else { format!(", {more} more in the log") };
            out.push(format!("  lost draws    {}{more}", named.join(", ")));
        }
        out
    }

    pub fn json(&self) -> String {
        let lost: Vec<String> = self.lost.iter().map(|(n, v)| format!("\"{n}\":{v}")).collect();
        let programs: Vec<String> = self.programs.iter().map(|(n, v)| format!("\"{n}\":{v}")).collect();
        format!(
            "{{\"asked_draws\":{},\"issued_draws\":{},\"asked_dispatches\":{},\"issued_dispatches\":{},\"policy_dispatches\":{},\"policy_dispatch_x\":{},\"movie_binds\":{},\"movie_draws\":{},\"policy_draws\":{},\"draws_watched\":{},\"lost\":{{{}}},\"policy_binds\":{{{}}}}}",
            self.draws.0,
            self.draws.1,
            self.dispatches.0,
            self.dispatches.1,
            self.policy_dispatches,
            self.policy_dispatch_x,
            self.movie_binds,
            self.movie_draws,
            self.policy_draws,
            self.draws_watched,
            lost.join(","),
            programs.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work(counters: &str, gpu: &str) -> Option<Work> {
        let c = Counters { fields: crate::report_pipelines::parse(counters) };
        let g = GpuStats { fields: crate::report_pipelines::parse(gpu) };
        Work::from(&c, Some(&g))
    }

    #[test]
    fn an_older_child_has_no_section() {
        assert_eq!(work("{\"taint.dropped_dispatches\":5}", "{}"), None);
    }

    #[test]
    fn what_a_switch_leaves_out_is_not_a_loss() {
        let w = work(
            "{\"work.asked.draws\":100,\"work.asked.dispatches\":80,\"work.issued.draws\":98,\"work.issued.dispatches\":30,\
             \"work.thread_dims\":7,\"work.movie_binds\":2,\"work.policy_programs\":2,\"work.policy.rt.66061e8b81ad4c12\":40,\
             \"work.policy.builder.8961485a51d21f55\":3,\"taint.dropped_dispatches\":43,\"taint.dropped_by_policy\":43}",
            "{\"null_interval.opened\":45,\"null_interval.dropped_draw\":2}",
        )
        .unwrap();
        assert_eq!(
            w.lines(),
            [
                "work          asked 100 draws, 80 dispatches; the card was asked to run 98 and 30",
                "  left out by a switch (harmless): 43 dispatches, 7 DispatchX, 2 movie binds; binds of 2 programs: rt.66061e8b81ad4c12 40, builder.8961485a51d21f55 3",
                "  LOST          none",
            ]
        );
    }

    #[test]
    fn movie_draws_and_policy_draws_replace_movie_binds_when_present() {
        // Like w367: 3,260 movie binds, 5,149 actual movie draws, 5,392 dropped draws -> 243 lost.
        let w = work(
            "{\"work.asked.draws\":10000,\"work.movie_binds\":3260,\"work.movie_draws\":5149,\"work.policy_draws\":0,\
             \"taint.dropped_dispatches\":4869888,\"taint.dropped_by_policy\":4869883,\"taint.dropped_non_policy\":0}",
            "{\"null_interval.opened\":5200,\"null_interval.dropped_draw\":5392}",
        )
        .unwrap();
        assert_eq!(w.lost, [("draws without a pipeline", 243)]);
        assert!(w.lines()[1].contains("5149 movie draws (3260 movie binds)"), "{}", w.lines()[1]);
        assert!(w.json().contains("\"movie_draws\":5149,\"policy_draws\":0"), "{}", w.json());

        // Never hide a real loss when movie_binds > movie_draws (movie bound without drawing).
        let w2 = work(
            "{\"work.asked.draws\":100,\"work.movie_binds\":50,\"work.movie_draws\":0,\"work.policy_draws\":10}",
            "{\"null_interval.opened\":20,\"null_interval.dropped_draw\":17}",
        )
        .unwrap();
        assert_eq!(w2.lost, [("draws without a pipeline", 7)]);
        assert!(w2.lines()[1].contains("0 movie draws, 10 policy draws (50 movie binds)"), "{}", w2.lines()[1]);
    }

    /// The figures of w352, which the report showed as 1.9 million null binds and nothing else.
    #[test]
    fn real_losses_are_named_by_cause() {
        let w = work(
            "{\"work.asked.draws\":7,\"work.movie_binds\":933,\"work.indirect_refused\":1,\"work.thread_dims\":9,\"work.thread_dims_live\":4,\
             \"taint.dropped_dispatches\":2264320,\"taint.dropped_by_policy\":2264315}",
            "{\"null_interval.opened\":9,\"null_interval.dropped_draw\":1067,\"indirect.zeroed_mesh\":460,\"indirect.zeroed_dispatch\":17}",
        )
        .unwrap();
        assert_eq!(
            w.lines()[2],
            "  LOST          134 draws without a pipeline, 5 dispatches without a pipeline, 460 indirect draws with bad arguments, \
             17 indirect dispatches with bad arguments, 1 indirect calls not recorded, 4 DispatchX in thread dimensions"
        );
        assert!(w.json().contains("\"indirect dispatches with bad arguments\":17"), "{}", w.json());
    }

    #[test]
    fn non_policy_dispatch_counter_overrides_skewed_difference() {
        let w = work(
            "{\"work.asked.draws\":7,\"taint.dropped_dispatches\":3072,\"taint.dropped_by_policy\":3071,\"taint.dropped_non_policy\":2}",
            "{\"null_interval.opened\":1,\"null_interval.dropped_draw\":0}",
        )
        .unwrap();
        assert_eq!(w.lost, [("dispatches without a pipeline", 2)]);
    }

    #[test]
    fn lost_draws_are_named_those_not_made_again_first() {
        let w = work(
            "{\"work.asked.draws\":7,\"lost_draw.at.aa+bb.2560x1440.f9.again\":3,\"lost_draw.at.cc+dd.512x512.f10.once\":1}",
            "{\"null_interval.opened\":2,\"null_interval.dropped_draw\":4}",
        )
        .unwrap();
        assert_eq!(w.lines()[3], "  lost draws    cc+dd.512x512.f10.once 1, aa+bb.2560x1440.f9.again 3");
    }

    #[test]
    fn a_run_that_did_not_count_dropped_draws_says_so() {
        let w = work("{\"work.asked.draws\":7}", "{}").unwrap();
        assert!(w.lines()[2].ends_with("needs VICTORY_GPU_TIMESTAMPS)"));
    }
}
