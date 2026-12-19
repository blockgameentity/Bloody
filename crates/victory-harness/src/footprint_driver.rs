//! The driver's host memory, the biggest part of `other anon` in the footprint, split by what the run's
//! own counters say owns it (`docs/status/driver-host-mem-2026-12-19.md`).
//!
//! `other.anon` is not Rust and not the title: mimalloc names its own mappings and the title's are
//! classed, so the unnamed host-range mappings are glibc `malloc` chunks of the NVIDIA driver
//! (`smaps.t<N>.malloc.hblkhd`, mapped chunks) are within 10 % of `other.anon` in the plain 60 s runs
//! w123, w135, w140 (5.0 vs 5.2, 5.0 vs 4.5, 5.0 vs 5.2 GiB; w131 sampled an earlier phase). They grow with the pipelines the driver holds, so the split is by live pipeline kind.
//!
//! The per-pipeline costs are a **least-squares fit** over 183 samples (67 runs) of w122..w140 (every one made
//! from the binary store, `VICTORY_PIPELINE_STORE=binary`, 60 s, hblkhd = 47 MB + 1.51 MB x library
//! parts + 1.17 MB x links + 2.68 MB x compute/whole pipelines): a model, not a measurement. The gate
//! `G20` (`gates/g20_driver_host_mem.rs`) measures the same figures directly on the device.

const MB: u64 = 1_000_000;
/// Fitted driver host bytes per live pre-rasterization or fragment library part.
pub const PART_BYTES: u64 = 1_507 * MB / 1000;
/// Fitted driver host bytes per live linked pipeline.
pub const LINK_BYTES: u64 = 1_170 * MB / 1000;
/// Fitted driver host bytes per live compute (or whole graphics) pipeline.
pub const COMPUTE_BYTES: u64 = 2_683 * MB / 1000;
const GIB: f64 = (1u64 << 30) as f64;

fn get(fields: &[(String, u64)], name: &str) -> Option<u64> {
    fields.iter().find(|(n, _)| n == name).map(|(_, v)| *v)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Driver {
    /// glibc's mapped chunks (`mallinfo2().hblkhd`) and how many (`hblks`).
    pub mapped: u64,
    pub blocks: u64,
    /// glibc arena bytes in use and free (`uordblks`, `fordblks`).
    pub arena_used: u64,
    pub arena_free: u64,
    /// Live pipelines by owner: pre-raster + fragment parts, linked pipelines, compute + whole.
    pub parts: u64,
    pub links: u64,
    pub computes: u64,
    pub live: u64,
    /// Bytes of stored binary the live pipelines were imported from.
    pub binary_bytes: u64,
    /// Library parts the eviction (`VICTORY_GPL_PART_KEEP`) destroyed.
    pub evicted: u64,
}

impl Driver {
    /// From the sample at second `t` (`None` for a run with no `malloc.*` fields).
    pub fn from_fields(fields: &[(String, u64)], t: u64) -> Option<Driver> {
        let m = |k: &str| get(fields, &format!("smaps.t{t}.malloc.{k}"));
        let o = |k: &str| get(fields, &format!("smaps.t{t}.own.pipelines.{k}")).unwrap_or(0);
        let mapped = m("hblkhd")?;
        Some(Driver {
            mapped,
            blocks: m("hblks").unwrap_or(0),
            arena_used: m("uordblks").unwrap_or(0),
            arena_free: m("fordblks").unwrap_or(0),
            parts: o("live.pre_raster") + o("live.fragment"),
            links: o("live.link"),
            computes: o("live.compute") + o("live.whole"),
            live: o("live.total"),
            binary_bytes: o("live.binary_bytes"),
            evicted: o("parts.evicted_pre_raster") + o("parts.evicted_fragment"),
        })
    }

    /// The model's bytes by owner: `[parts, links, computes]`.
    pub fn model(&self) -> [u64; 3] {
        [self.parts * PART_BYTES, self.links * LINK_BYTES, self.computes * COMPUTE_BYTES]
    }

    /// Mapped chunks the model does not name (a negative residual reads as 0).
    pub fn rest(&self) -> u64 {
        self.mapped.saturating_sub(self.model().iter().sum())
    }

    /// The footprint lines; `other_anon` is the run's `other.anon` PSS.
    pub fn lines(&self, other_anon: u64) -> Vec<String> {
        let g = |b: u64| b as f64 / GIB;
        let [parts, links, computes] = self.model();
        let share = if other_anon > 0 { format!(", {:.0}% of other anon", 100.0 * self.mapped as f64 / other_anon as f64) } else { String::new() };
        let mut out = vec![format!(
            "  driver host memory {:.2} GiB = glibc mapped chunks ({} blocks{share}); model by live pipeline: {} library parts {:.2} + {} links {:.2} + {} compute/whole {:.2} + unexplained {:.2} GiB; {:.2} GiB of stored binary behind {} live pipelines",
            g(self.mapped),
            self.blocks,
            self.parts,
            g(parts),
            self.links,
            g(links),
            self.computes,
            g(computes),
            g(self.rest()),
            g(self.binary_bytes),
            self.live
        )];
        if self.evicted > 0 {
            out.push(format!("  {} library parts were destroyed by VICTORY_GPL_PART_KEEP (compare the parts term above with a run without it)", self.evicted));
        }
        out
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"mapped\":{},\"blocks\":{},\"arena_used\":{},\"arena_free\":{},\"parts\":{},\"links\":{},\"computes\":{},\"live\":{},\"binary_bytes\":{},\"evicted\":{},\"model_bytes\":{:?},\"rest\":{},\"model\":\"driver host bytes = {PART_BYTES} x parts + {LINK_BYTES} x links + {COMPUTE_BYTES} x compute/whole (fit of w122..w140)\"}}",
            self.mapped,
            self.blocks,
            self.arena_used,
            self.arena_free,
            self.parts,
            self.links,
            self.computes,
            self.live,
            self.binary_bytes,
            self.evicted,
            self.model(),
            self.rest()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields(t: u64, items: &[(&str, u64)]) -> Vec<(String, u64)> {
        items.iter().map(|(k, v)| (format!("smaps.t{t}.{k}"), *v)).collect()
    }

    /// w140 side 2 at 60 s: the model reaches the measured hblkhd to within 0.4 GiB.
    #[test]
    fn the_fit_reproduces_the_w140_sample() {
        let f = fields(60, &[
            ("malloc.hblkhd", 5_342_392_480),
            ("malloc.hblks", 5722),
            ("own.pipelines.live.pre_raster", 476),
            ("own.pipelines.live.fragment", 730),
            ("own.pipelines.live.link", 883),
            ("own.pipelines.live.compute", 860),
            ("own.pipelines.live.whole", 80),
            ("own.pipelines.live.total", 3067),
            ("own.pipelines.live.binary_bytes", 4_729_246_312),
        ]);
        let d = Driver::from_fields(&f, 60).unwrap();
        assert_eq!((d.parts, d.links, d.computes), (1206, 883, 940));
        let model: u64 = d.model().iter().sum();
        assert!(model.abs_diff(d.mapped) < 400 << 20, "{model} vs {}", d.mapped);
        let text = d.lines(5_429_455 << 10).join("\n");
        assert!(text.contains("1206 library parts") && text.contains("883 links") && text.contains("940 compute/whole"), "{text}");
        assert!(text.contains("96% of other anon") || text.contains("97% of other anon"), "{text}");
        assert!(d.json().contains("\"parts\":1206"));
    }

    #[test]
    fn a_run_without_malloc_fields_has_no_driver_split() {
        assert!(Driver::from_fields(&fields(60, &[("pss_kb", 1)]), 60).is_none());
    }

    #[test]
    fn a_model_larger_than_the_chunks_leaves_no_negative_rest() {
        let f = fields(20, &[("malloc.hblkhd", 1 << 20), ("own.pipelines.live.compute", 100), ("own.pipelines.parts.evicted_fragment", 7)]);
        let d = Driver::from_fields(&f, 20).unwrap();
        assert_eq!(d.rest(), 0);
        assert!(d.lines(0).iter().any(|l| l.contains("7 library parts were destroyed")));
    }
}
