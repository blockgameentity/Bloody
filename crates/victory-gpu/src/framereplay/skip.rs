//! Draws a replay leaves out, for bisecting a picture:
//! `VICTORY_SKIP_SHADERS=<hash,...>` (the live switch's name, so `--ab` sides
//! carry it) drops every draw whose bound graphics pipeline has a stage of that
//! hash; `VICTORY_REPLAY_SKIP_CMDS=<stream>:<first>-<last>,...` drops the draws
//! among those commands of a stream.

use std::collections::BTreeSet;

use victory_vulkan::capture::CmdRec;
use victory_vulkan::capture::model::Meta;

fn is_draw(c: &CmdRec) -> bool {
    c.name().starts_with("draw") || c.name().starts_with("multi_draw")
}

/// What the two variables ask for.
#[derive(Default, Debug, PartialEq)]
pub(crate) struct Skip {
    hashes: Vec<String>,
    ranges: Vec<(usize, usize, usize)>,
    streams: Vec<usize>,
}

impl Skip {
    pub(crate) fn from_env() -> Self {
        let mut s = Self::parse(&std::env::var("VICTORY_SKIP_SHADERS").unwrap_or_default(), &std::env::var("VICTORY_REPLAY_SKIP_CMDS").unwrap_or_default());
        s.streams = Self::streams(&std::env::var("VICTORY_REPLAY_SKIP_STREAMS").unwrap_or_default());
        s
    }

    pub(crate) fn parse(hashes: &str, ranges: &str) -> Self {
        let hashes = hashes.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
        let ranges = ranges
            .split(',')
            .filter_map(|r| {
                let (s, span) = r.trim().split_once(':')?;
                let (a, b) = span.split_once('-').unwrap_or((span, span));
                Some((s.parse().ok()?, a.parse().ok()?, b.parse().ok()?))
            })
            .collect();
        Self { hashes, ranges, streams: Vec::new() }
    }

    /// `VICTORY_REPLAY_SKIP_STREAMS=<n>,<a>..<b>`: whole streams left out (a stream that ran past the bound, say).
    fn streams(v: &str) -> Vec<usize> {
        v.split(',')
            .flat_map(|r| {
                let r = r.trim();
                let (a, b) = r.split_once("..").unwrap_or((r, r));
                match (a.parse::<usize>(), b.parse::<usize>()) {
                    (Ok(a), Ok(b)) => (a..=b).collect(),
                    _ => Vec::new(),
                }
            })
            .collect()
    }

    pub(crate) fn skips_stream(&self, si: usize) -> bool {
        self.streams.contains(&si)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.hashes.is_empty() && self.ranges.is_empty() && self.streams.is_empty()
    }

    /// Indices of `sub` (stream `si`, the capture's own handles) to leave out.
    pub(crate) fn drawn_out(&self, si: usize, sub: &[CmdRec], meta: &Meta) -> BTreeSet<usize> {
        let mut out = BTreeSet::new();
        let mut hit = false;
        for (ci, c) in sub.iter().enumerate() {
            if let CmdRec::BindPipeline { compute: false, pipeline, .. } = c {
                hit = meta
                    .pipelines
                    .iter()
                    .find(|p| p.handle == *pipeline)
                    .is_some_and(|p| p.stages.iter().any(|s| self.hashes.iter().any(|h| *h == s.hash)));
            }
            let ranged = self.ranges.iter().any(|&(s, a, b)| s == si && (a..=b).contains(&ci));
            if is_draw(c) && (hit || ranged) {
                out.insert(ci);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_and_ranges_parse() {
        let _serial = crate::test_serial::lock();
        let s = Skip::parse("ABC, def", "66:10-20,67:5");
        assert_eq!(s.hashes, vec!["abc".to_owned(), "def".to_owned()]);
        assert_eq!(s.ranges, vec![(66, 10, 20), (67, 5, 5)]);
        assert!(Skip::parse("", "").is_empty());
    }

    #[test]
    fn only_draws_in_a_range_are_left_out() {
        let _serial = crate::test_serial::lock();
        let sub = vec![CmdRec::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }, CmdRec::EndRendering, CmdRec::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }];
        let s = Skip::parse("", "4:0-1");
        assert_eq!(s.drawn_out(4, &sub, &Meta::default()), BTreeSet::from([0]));
        assert!(s.drawn_out(5, &sub, &Meta::default()).is_empty());
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;

    #[test]
    fn streams_parse_singles_and_ranges() {
        let _serial = crate::test_serial::lock();
        assert_eq!(Skip::streams("56, 60..62,x"), vec![56, 60, 61, 62]);
        assert!(Skip::streams("").is_empty());
    }
}
