//! The `footprint` section: host PSS split by owner and the VRAM ledger, as one
//! table against the console's 13.5 GB title budget and the 6 GB VRAM budget
//! (`docs/design/memfoot.md`). Read from the child's own counters: the
//! `smaps.t<N>.*` samples (latest one) and the `footprint.vram.*` ledger.

use crate::report::json_quoted;

/// The Series X title budget the host side is held against, GiB.
pub const HOST_BUDGET_GIB: f64 = 13.5;
/// The VRAM budget (a 6 GB card), GiB.
pub const VRAM_BUDGET_GIB: f64 = 6.0;
const GIB: f64 = (1u64 << 30) as f64;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Footprint {
    /// Seconds into the run of the sample used.
    pub at_s: u64,
    pub mappings: u64,
    pub host_pss: u64,
    pub title_memfd: u64,
    pub title_anon: u64,
    pub other_anon: u64,
    pub mimalloc: u64,
    pub files: u64,
    pub heap: u64,
    pub rest: u64,
    pub vram_textures: u64,
    pub vram_writable: u64,
    pub vram_other: u64,
    pub vram_big: u64,
    pub vram_ledger: bool,
    /// The driver's own usage figure at the sample (`usage_device_bytes`).
    pub vram_usage: u64,
    /// `--max-vram` peaks, MiB: the whole card and the child's own (0 = not read).
    pub vram_peak_card: u64,
    pub vram_peak_own: u64,
    /// `VICTORY_VRAM_POOL`: the title's GPU-only pool in VRAM (`phys.vram.bytes_live`), chunks and
    /// CPU/pressure demotions (none of it is a host page: it replaces a host import).
    pub vram_pool: [u64; 4],
    /// `--idle-probe` readings: anonymous memory not touched for N seconds.
    pub idle: Vec<crate::idle_probe::Idle>,
}

fn get(fields: &[(String, u64)], name: &str) -> Option<u64> {
    fields.iter().find(|(n, _)| n == name).map(|(_, v)| *v)
}

/// Attaches the idle-probe readings and the `--max-vram` peaks (a run with neither keeps its footprint as it was).
pub fn attach(footprint: &mut Option<Footprint>, idle: &[crate::idle_probe::Idle], vram: &crate::vram_watch::Watch) {
    if !idle.is_empty() {
        footprint.get_or_insert_with(Default::default).idle = idle.to_vec();
    }
    vram.apply(footprint);
}

impl Footprint {
    pub fn from_fields(fields: &[(String, u64)]) -> Option<Footprint> {
        let at_s = fields
            .iter()
            .filter_map(|(n, _)| n.strip_prefix("smaps.t")?.strip_suffix(".pss_kb")?.parse::<u64>().ok())
            .max();
        let mut f = Footprint::default();
        if let Some(t) = at_s {
            let p = format!("smaps.t{t}.");
            f.at_s = t;
            f.mappings = get(fields, &format!("{p}mappings")).unwrap_or(0);
            f.host_pss = get(fields, &format!("{p}pss_kb")).unwrap_or(0) << 10;
            f.vram_usage = get(fields, &format!("{p}usage_device_bytes")).unwrap_or(0);
            for (n, v) in fields {
                let Some(rest) = n.strip_prefix(&p).and_then(|r| r.strip_suffix(".pss_kb")) else { continue };
                let Some((class, backing)) = rest.split_once('.') else { continue };
                let bytes = v << 10;
                match (class, backing) {
                    (_, "memfd_xmem") => f.title_memfd += bytes,
                    ("wc" | "uc" | "cached", "anon") => f.title_anon += bytes,
                    (_, "anon") => f.other_anon += bytes,
                    (_, "mimalloc") => f.mimalloc += bytes,
                    (_, "file") => f.files += bytes,
                    (_, "heap") => f.heap += bytes,
                    _ => f.rest += bytes,
                }
            }
        }
        let l = |k: &str| get(fields, &format!("footprint.vram.{k}"));
        if let (Some(t), Some(w), Some(o)) = (l("textures_bytes"), l("writable_bytes"), l("other_bytes")) {
            (f.vram_textures, f.vram_writable, f.vram_other) = (t, w, o);
            f.vram_ledger = true;
            f.vram_big = l("big_bytes").unwrap_or(0);
        }
        let v = |k: &str| get(fields, &format!("phys.vram.{k}")).unwrap_or(0);
        f.vram_pool = [v("bytes_live"), v("chunks_live"), v("demoted.cpu"), v("demoted.pressure")];
        (at_s.is_some() || f.vram_ledger).then_some(f)
    }

    pub fn load(counters: Option<&crate::report_counters::Counters>) -> Option<Footprint> {
        Footprint::from_fields(&counters?.fields)
    }

    pub fn vram_total(&self) -> u64 {
        if self.vram_ledger { self.vram_textures + self.vram_writable + self.vram_other } else { self.vram_usage }
    }

    pub fn lines(&self) -> Vec<String> {
        let g = |b: u64| format!("{:5.2} GiB", b as f64 / GIB);
        let mut out = Vec::new();
        if self.host_pss > 0 {
            let host = self.host_pss as f64 / GIB;
            out.push(format!(
                "footprint     host PSS {host:.2} GiB of the {HOST_BUDGET_GIB} GiB Series X budget ({:.0}%), sample at {} s, {} mappings",
                100.0 * host / HOST_BUDGET_GIB,
                self.at_s,
                self.mappings
            ));
            for (what, b) in [
                ("title memfd (XMem physical pages)", self.title_memfd),
                ("title anon (VirtualAlloc/commit heaps)", self.title_anon),
                ("other anon (title heaps + glibc arenas + driver)", self.other_anon),
                ("mimalloc (our Rust heap)", self.mimalloc),
                ("files (shaders.rpf containers, driver libs, caches)", self.files),
                ("glibc main heap + other", self.heap + self.rest),
            ] {
                out.push(format!("  {} {what}", g(b)));
            }
        }
        for i in &self.idle {
            let c = &i.classes;
            let cell = |name: &str, b: crate::idle_probe::Bytes| format!("{name} {} of {} MiB", crate::idle_probe::mib(b.idle), crate::idle_probe::mib(b.anon));
            out.push(format!(
                "footprint     idle after {} s (anonymous, not referenced since clear_refs): {}, {}, {}",
                i.after_s,
                cell("title anon", c.title_anon),
                cell("mimalloc", c.mimalloc),
                cell("glibc arenas", c.arenas)
            ));
        }
        if self.vram_peak_card > 0 || self.vram_peak_own > 0 {
            out.push(format!(
                "footprint     VRAM peak (--max-vram): card {} MiB (whole device, desktop included), own {}",
                self.vram_peak_card,
                if self.vram_peak_own > 0 { format!("{} MiB", self.vram_peak_own) } else { "not listed by nvidia-smi".to_owned() }
            ));
        }
        let total = self.vram_total();
        if total > 0 {
            let vram = total as f64 / GIB;
            out.push(format!(
                "footprint     VRAM {vram:.2} GiB of the {VRAM_BUDGET_GIB} GiB budget ({:.0}%){}",
                100.0 * vram / VRAM_BUDGET_GIB,
                if self.vram_ledger { "" } else { " (driver usage figure; no footprint.vram.* ledger in this run)" }
            ));
            if self.vram_ledger {
                for (what, b) in [
                    ("textures made from title memory (also held in host memfd: duplicated)", self.vram_textures),
                    ("GPU-written images (render targets, UAV, depth)", self.vram_writable),
                    ("other images", self.vram_other),
                ] {
                    out.push(format!("  {} {what}", g(b)));
                }
                if self.vram_usage > 0 {
                    out.push(format!("  {} driver usage figure (all VRAM, samples)", g(self.vram_usage)));
                }
            }
            if self.vram_pool[1] > 0 {
                let [_, n, cpu, pressure] = self.vram_pool;
                out.push(format!("  {} title GPU-only pool born in VRAM, no host copy ({n} chunks; demoted cpu {cpu}, pressure {pressure})", g(self.vram_pool[0])));
            }
        }
        out
    }

    pub fn json(&self) -> String {
        let idle: Vec<String> = self
            .idle
            .iter()
            .map(|i| {
                let c = &i.classes;
                format!(
                    "{{\"after_s\":{},\"title_anon\":[{},{}],\"mimalloc\":[{},{}],\"arenas\":[{},{}]}}",
                    i.after_s, c.title_anon.anon, c.title_anon.idle, c.mimalloc.anon, c.mimalloc.idle, c.arenas.anon, c.arenas.idle
                )
            })
            .collect();
        format!(
            "{{\"at_s\":{},\"host_pss\":{},\"title_memfd\":{},\"title_anon\":{},\"other_anon\":{},\"mimalloc\":{},\"files\":{},\"heap\":{},\"rest\":{},\"host_budget_gib\":{HOST_BUDGET_GIB},\"vram_total\":{},\"vram_textures\":{},\"vram_writable\":{},\"vram_other\":{},\"vram_usage\":{},\"vram_pool\":{},\"vram_peak_card_mib\":{},\"vram_peak_own_mib\":{},\"vram_budget_gib\":{VRAM_BUDGET_GIB},\"idle\":[{}],\"note\":{}}}",
            self.at_s,
            self.host_pss,
            self.title_memfd,
            self.title_anon,
            self.other_anon,
            self.mimalloc,
            self.files,
            self.heap,
            self.rest,
            self.vram_total(),
            self.vram_textures,
            self.vram_writable,
            self.vram_other,
            self.vram_usage,
            self.vram_pool[0],
            self.vram_peak_card,
            self.vram_peak_own,
            idle.join(","),
            json_quoted("PSS bytes; other_anon mixes title heaps, glibc arenas and driver host memory (not separable)")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<(String, u64)> {
        crate::report_pipelines::parse(include_str!("../fixtures/counters-footprint.json"))
    }

    #[test]
    fn the_latest_sample_is_split_by_owner() {
        let f = Footprint::from_fields(&fixture()).unwrap();
        assert_eq!(f.at_s, 90);
        assert!(f.host_pss > (10u64 << 30) && f.host_pss < (20u64 << 30));
        assert!(f.title_memfd > 0 && f.title_anon > 0 && f.mimalloc > 0 && f.files > 0);
        // Every class is accounted for, to within the mappings with no pss line.
        let sum = f.title_memfd + f.title_anon + f.other_anon + f.mimalloc + f.files + f.heap + f.rest;
        assert!(sum <= f.host_pss + (64 << 20) && sum + (1 << 30) >= f.host_pss, "{sum} vs {}", f.host_pss);
        assert!(f.vram_ledger);
        assert_eq!(f.vram_textures, 4_663_525_376);
        assert_eq!(f.vram_total(), 4_663_525_376 + 2_013_265_920 + 805_306_368);
    }

    #[test]
    fn the_table_names_both_budgets() {
        let text = Footprint::from_fields(&fixture()).unwrap().lines().join("\n");
        assert!(text.contains("of the 13.5 GiB Series X budget"), "{text}");
        assert!(text.contains("of the 6 GiB budget"), "{text}");
        assert!(text.contains("title memfd") && text.contains("mimalloc") && text.contains("duplicated"), "{text}");
    }

    #[test]
    fn nothing_to_say_without_counters() {
        assert!(Footprint::from_fields(&[]).is_none());
        let only_budget = vec![("smaps.t20.pss_kb".to_owned(), 1024), ("smaps.t20.usage_device_bytes".to_owned(), 1 << 30)];
        let f = Footprint::from_fields(&only_budget).unwrap();
        assert!(f.lines().join("\n").contains("driver usage figure"));
    }
}

#[cfg(test)]
mod vram_peak_tests {
    use super::*;

    #[test]
    fn vram_peaks_print_and_serialise() {
        let f = Footprint { vram_peak_card: 21000, vram_peak_own: 12000, ..Footprint::default() };
        assert!(f.lines().iter().any(|l| l.contains("card 21000 MiB") && l.contains("own 12000 MiB")));
        assert!(f.json().contains("\"vram_peak_card_mib\":21000"));
        let g = Footprint { vram_peak_card: 5, ..Footprint::default() };
        assert!(g.lines()[0].contains("not listed"));
    }

    #[test]
    fn the_pool_in_vram_is_its_own_line() {
        let gib = 1u64 << 30;
        let fields: Vec<(String, u64)> = [
            ("smaps.t30.pss_kb", 1024),
            ("smaps.t30.usage_device_bytes", 8 * gib),
            ("phys.vram.bytes_live", 3 * gib),
            ("phys.vram.chunks_live", 12),
            ("phys.vram.demoted.cpu", 1),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        let f = Footprint::from_fields(&fields).unwrap();
        let text = f.lines().join("\n");
        assert!(text.contains(" 3.00 GiB title GPU-only pool born in VRAM") && text.contains("12 chunks; demoted cpu 1, pressure 0"), "{text}");
        assert!(f.json().contains(&format!("\"vram_pool\":{}", 3 * gib)));
    }
}
