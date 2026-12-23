//! Whether the host's ray tracing structures held the whole scene: the
//! `dxr.instances_*` counts of the top levels read back (`victory-gpu`
//! `dxr_record::tally`), as averages over the frames that had one, and the
//! `dxr.*` counters a complete run leaves at 0. No section without `dxr.*`
//! counters (host ray tracing off).

use crate::report_counters::Counters;

/// Counters that mean part of the scene is missing or wrong.
const MUST_BE_ZERO: [&str; 6] = ["over_budget", "alloc_failed", "unpublished", "views_no_cell", "views_async_compute", "instance_tally_bad"];
const CLASSES: [&str; 4] = ["resolved", "missed", "degenerate", "empty"];

#[derive(Debug, PartialEq, Eq)]
pub struct Dxr {
    /// Sums over every top level read back.
    pub totals: [u64; 4],
    /// Frames that had one of them.
    pub frames: u64,
    /// Top levels submitted with a count, and those read back (the last ones
    /// of a run have not retired when it ends).
    pub builds: u64,
    pub read: u64,
    /// Structures not made, whatever the reason.
    pub refused: u64,
    pub flagged: Vec<(&'static str, u64)>,
}

impl Dxr {
    pub fn from(counters: &Counters) -> Option<Dxr> {
        counters.fields.iter().any(|(n, _)| n.starts_with("dxr.")).then(|| {
            let g = |n: &str| counters.get(&format!("dxr.{n}"));
            Dxr {
                totals: CLASSES.map(|c| g(&format!("instances_{c}"))),
                frames: g("instance_frames"),
                builds: g("instance_builds"),
                read: g("instance_builds_read"),
                refused: g("refused"),
                flagged: MUST_BE_ZERO.iter().map(|&n| (n, g(n))).filter(|f| f.1 != 0).collect(),
            }
        })
    }

    pub fn line(&self) -> String {
        let mut line = if self.frames == 0 {
            format!("dxr           no top-level instance count was read back ({} top levels submitted)", self.builds)
        } else {
            let per = |v: u64| format!("{:.1}", v as f64 / self.frames as f64);
            let [r, m, d, e] = self.totals.map(per);
            format!(
                "dxr           {} instances/frame: {r} resolved, {m} missed, {d} degenerate, {e} empty ({} frames, {} of {} top levels read)",
                per(self.totals.iter().sum()),
                self.frames,
                self.read,
                self.builds
            )
        };
        if self.refused != 0 {
            line += &format!(" | refused {}", self.refused);
        }
        for (name, v) in &self.flagged {
            line += &format!(" | MUST BE 0: dxr.{name}={v}");
        }
        line
    }

    pub fn json(&self) -> String {
        let classes: Vec<String> = CLASSES.iter().zip(self.totals).map(|(c, v)| format!("\"{c}\":{v}")).collect();
        let flagged: Vec<String> = self.flagged.iter().map(|(n, v)| format!("\"{n}\":{v}")).collect();
        format!(
            "{{{},\"frames\":{},\"builds\":{},\"builds_read\":{},\"refused\":{},\"nonzero\":{{{}}}}}",
            classes.join(","),
            self.frames,
            self.builds,
            self.read,
            self.refused,
            flagged.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counters(text: &str) -> Counters {
        Counters { fields: crate::report_pipelines::parse(text) }
    }

    #[test]
    fn a_run_without_host_ray_tracing_has_no_line() {
        assert_eq!(Dxr::from(&counters("{\"import.made\":1}")), None);
    }

    #[test]
    fn instances_are_per_frame_and_bad_counters_are_flagged() {
        let d = Dxr::from(&counters(
            "{\"dxr.instances_resolved\":900,\"dxr.instances_missed\":50,\"dxr.instances_degenerate\":2,\"dxr.instances_empty\":48,\
             \"dxr.instance_frames\":4,\"dxr.instance_builds\":9,\"dxr.instance_builds_read\":8,\"dxr.refused\":0,\"dxr.over_budget\":0}",
        ))
        .unwrap();
        assert_eq!(
            d.line(),
            "dxr           250.0 instances/frame: 225.0 resolved, 12.5 missed, 0.5 degenerate, 12.0 empty (4 frames, 8 of 9 top levels read)"
        );
        assert_eq!(d.json(), "{\"resolved\":900,\"missed\":50,\"degenerate\":2,\"empty\":48,\"frames\":4,\"builds\":9,\"builds_read\":8,\"refused\":0,\"nonzero\":{}}");
        let d = Dxr::from(&counters("{\"dxr.refused\":3,\"dxr.over_budget\":2,\"dxr.instance_tally_bad\":1}")).unwrap();
        assert_eq!(
            d.line(),
            "dxr           no top-level instance count was read back (0 top levels submitted) | refused 3 | MUST BE 0: dxr.over_budget=2 | MUST BE 0: dxr.instance_tally_bad=1"
        );
    }
}
