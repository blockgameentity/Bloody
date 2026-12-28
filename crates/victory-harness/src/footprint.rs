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
    /// glibc heaps outside the title (`other.arena`, a 64 MiB-alignment rule; 0 in runs before it).
    pub arenas: u64,
    pub arena_heaps: u64,
    /// `pipeline_cache.*`: bytes handed to the driver from the cache files (held in `other_anon`),
    /// saves, merges, the largest heap copy a load or save held, the slowest save in ms.
    pub pipeline_cache: [u64; 5],
    /// `pipeline_binary.*` (`VICTORY_PIPELINE_STORE=binary`): active, hits, misses, published, bytes read.
    pub pipeline_binary: [u64; 5],
    /// `other_anon` split by owner (the driver's glibc chunks, by live pipeline kind): runs with `malloc.*` samples.
    pub driver: Option<crate::footprint_driver::Driver>,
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
    /// Every `vkAllocateMemory` by owner at the same sample (`vram_alloc.*`): runs since 2026-12-26.
    pub allocations: Option<crate::footprint_vram::Allocations>,
    /// `--max-vram` peaks, MiB: the whole card and the child's own (0 = not read).
    pub vram_peak_card: u64,
    pub vram_peak_own: u64,
    /// `VICTORY_VRAM_POOL`: the title's GPU-only pool in VRAM (`phys.vram.bytes_live`), chunks and
    /// CPU/pressure demotions (none of it is a host page: it replaces a host import).
    pub vram_pool: [u64; 4],
    /// `--idle-probe` readings: anonymous memory not touched for N seconds.
    pub idle: Vec<crate::idle_probe::Idle>,
    /// The `nvidia-smi` clock line (`gpu_clocks::line`): the card's SM clock during the run, so an A/B can tell clock from change.
    pub clocks: Option<String>,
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
            f.arena_heaps = get(fields, &format!("{p}arena_heaps")).unwrap_or(0);
            f.allocations = crate::footprint_vram::Allocations::from_fields(fields, &p);
            f.driver = crate::footprint_driver::Driver::from_fields(fields, t);
            for (n, v) in fields {
                let Some(rest) = n.strip_prefix(&p).and_then(|r| r.strip_suffix(".pss_kb")) else { continue };
                let Some((class, backing)) = rest.split_once('.') else { continue };
                // Detail breakdowns (`other_anon_vma.*`, `anon_sig.*`, `anon_top.*`, etc.)
                // share the `smaps.t<N>.*.*.pss_kb` suffix; only `<class>.<backing>` totals sum to `pss_kb`.
                if !matches!(class, "wc" | "uc" | "cached" | "other") || backing.contains('.') {
                    continue;
                }
                let bytes = v << 10;
                match (class, backing) {
                    (_, "memfd_xmem") => f.title_memfd += bytes,
                    ("wc" | "uc" | "cached", "anon") => f.title_anon += bytes,
                    (_, "anon") => f.other_anon += bytes,
                    (_, "arena") => f.arenas += bytes,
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
        let c = |k: &str| get(fields, &format!("pipeline_cache.{k}")).unwrap_or(0);
        f.pipeline_cache = [c("loaded_bytes"), c("saves"), c("merges"), c("heap_copy_max_bytes"), c("save_ms_max")];
        let b = |k: &str| get(fields, &format!("pipeline_binary.{k}")).unwrap_or(0);
        f.pipeline_binary = [b("active"), b("hits"), b("misses"), b("published"), b("bytes_read")];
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
            // Runs before the arena split have no `other.arena`: their glibc heaps are in other anon.
            let split = self.arenas > 0 || self.arena_heaps > 0;
            let arenas = format!("glibc arenas ({} heaps of <= 64 MiB: driver and compiler threads)", self.arena_heaps);
            for (what, b) in [
                ("title memfd (XMem physical pages)", self.title_memfd),
                ("title anon (VirtualAlloc/commit heaps)", self.title_anon),
                (if split { "other anon (title .data + driver host allocations, pipeline caches)" } else { "other anon (title heaps + glibc arenas + driver)" }, self.other_anon),
                (if split { arenas.as_str() } else { "" }, self.arenas),
                ("mimalloc (our Rust heap)", self.mimalloc),
                ("files (shaders.rpf containers, driver libs, caches)", self.files),
                ("glibc main heap + other", self.heap + self.rest),
            ] {
                if !what.is_empty() {
                    out.push(format!("  {} {what}", g(b)));
                }
            }
            if let Some(driver) = &self.driver {
                out.extend(driver.lines(self.other_anon));
            }
            let [loaded, saves, merges, heap_copy, save_ms] = self.pipeline_cache;
            if loaded > 0 || saves > 0 {
                out.push(format!(
                    "  {} pipeline caches handed to the driver (of other anon: the driver keeps them); {saves} saves ({merges} merged, slowest {save_ms} ms), largest heap copy {}",
                    g(loaded),
                    if heap_copy > 0 { g(heap_copy).trim().to_owned() } else { "none (mapped files)".to_owned() }
                ));
            }
            let [active, hits, misses, published, read] = self.pipeline_binary;
            if active > 0 {
                out.push(format!(
                    "  pipeline binary store: {hits} made from binaries ({} read, none kept), {misses} compiled, {published} stored; no pipeline cache loaded",
                    g(read).trim()
                ));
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
        out.extend(self.clocks.clone());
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
            if let Some(allocations) = &self.allocations {
                out.extend(allocations.lines(self.at_s, self.vram_usage));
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
            "{{\"at_s\":{},\"host_pss\":{},\"title_memfd\":{},\"title_anon\":{},\"other_anon\":{},\"arenas\":{},\"arena_heaps\":{},\"pipeline_cache\":[{},{},{},{},{}],\"mimalloc\":{},\"files\":{},\"heap\":{},\"rest\":{},\"host_budget_gib\":{HOST_BUDGET_GIB},\"vram_total\":{},\"vram_textures\":{},\"vram_writable\":{},\"vram_other\":{},\"vram_usage\":{},\"vram_pool\":{},\"vram_peak_card_mib\":{},\"vram_peak_own_mib\":{},\"vram_budget_gib\":{VRAM_BUDGET_GIB},\"idle\":[{}],\"vram_alloc\":{},\"driver\":{},\"note\":{}}}",
            self.at_s,
            self.host_pss,
            self.title_memfd,
            self.title_anon,
            self.other_anon,
            self.arenas,
            self.arena_heaps,
            self.pipeline_cache[0],
            self.pipeline_cache[1],
            self.pipeline_cache[2],
            self.pipeline_cache[3],
            self.pipeline_cache[4],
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
            self.allocations.as_ref().map_or_else(|| "null".to_owned(), crate::footprint_vram::Allocations::json),
            self.driver.as_ref().map_or_else(|| "null".to_owned(), crate::footprint_driver::Driver::json),
            json_quoted("PSS bytes; other_anon = title .data + driver host memory (+ glibc arenas in runs before the arena split); pipeline_cache = [loaded, saves, merges, heap_copy_max, save_ms_max]")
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
        let sum = f.title_memfd + f.title_anon + f.other_anon + f.arenas + f.mimalloc + f.files + f.heap + f.rest;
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

    /// Real `smaps.t90.*` counters from `target/loop/w320-paired/counters-1-1.json`:
    /// `other_anon_vma.*`, `anon_sig.*`, and `anon_top.*` are detail breakdowns and
    /// must not be added to `rest` on top of the `<class>.<backing>` totals.
    #[test]
    fn detail_counters_are_not_added_to_the_totals() {
        let fields: Vec<(String, u64)> = [
            ("smaps.t90.pss_kb", 18_799_096),
            ("smaps.t90.mappings", 46_518),
            ("smaps.t90.arena_heaps", 13),
            ("smaps.t90.cached.anon.pss_kb", 1_194_112),
            ("smaps.t90.cached.memfd_xmem.pss_kb", 2_121_785),
            ("smaps.t90.other.anon.pss_kb", 5_120_447),
            ("smaps.t90.other.arena.pss_kb", 217_937),
            ("smaps.t90.other.file.pss_kb", 508_536),
            ("smaps.t90.other.heap.pss_kb", 139_244),
            ("smaps.t90.other.memfd_xmem.pss_kb", 7_004_989),
            ("smaps.t90.other.mimalloc.pss_kb", 1_540_504),
            ("smaps.t90.wc.memfd_xmem.pss_kb", 951_541),
            ("smaps.t90.other_anon_vma.1m_8m.pss_kb", 1_685_740),
            ("smaps.t90.other_anon_vma.8m_32m.pss_kb", 2_504_388),
            ("smaps.t90.other_anon_vma.ge32m.pss_kb", 647_452),
            ("smaps.t90.other_anon_vma.lt1m.pss_kb", 240_132),
            ("smaps.t90.anon_sig.other.pss_kb", 4_812_596),
            ("smaps.t90.anon_sig.unreadable.pss_kb", 10_332),
            ("smaps.t90.anon_sig.zero.pss_kb", 14_652),
            ("smaps.t90.anon_top.0.pss_kb", 70_476),
            ("smaps.t90.anon_top.1.pss_kb", 56_092),
            ("smaps.t90.anon_top.2.pss_kb", 55_876),
            ("smaps.t90.anon_top.3.pss_kb", 55_844),
            ("smaps.t90.anon_top.4.pss_kb", 46_312),
            ("smaps.t90.anon_top.5.pss_kb", 43_644),
            ("smaps.t90.anon_top.6.pss_kb", 43_116),
            ("smaps.t90.anon_top.7.pss_kb", 40_068),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        let f = Footprint::from_fields(&fields).unwrap();
        assert_eq!(f.at_s, 90);
        assert_eq!(f.rest, 0);
        assert_eq!(f.heap, 139_244 << 10);
        assert_eq!(f.other_anon, 5_120_447 << 10);
        assert_eq!(f.arenas, 217_937 << 10);
        assert_eq!(f.files, 508_536 << 10);
        let sum = f.title_memfd + f.title_anon + f.other_anon + f.arenas + f.mimalloc + f.files + f.heap + f.rest;
        assert_eq!(sum >> 10, 18_799_095);
        assert!(sum <= f.host_pss && f.host_pss - sum <= 1024);
        let text = f.lines().join("\n");
        assert!(text.contains(" 0.13 GiB glibc main heap + other"), "{text}");
    }
}

#[cfg(test)]
mod vram_peak_tests {
    use super::*;

    #[test]
    fn the_clock_line_is_printed_when_a_run_sampled_one() {
        let f = Footprint { clocks: Some("footprint     GPU clocks (test)".to_owned()), ..Footprint::default() };
        assert!(f.lines().iter().any(|l| l.contains("GPU clocks (test)")));
        assert!(Footprint::default().lines().iter().all(|l| !l.contains("GPU clocks")));
    }

    #[test]
    fn vram_peaks_print_and_serialise() {
        let f = Footprint { vram_peak_card: 21000, vram_peak_own: 12000, ..Footprint::default() };
        assert!(f.lines().iter().any(|l| l.contains("card 21000 MiB") && l.contains("own 12000 MiB")));
        assert!(f.json().contains("\"vram_peak_card_mib\":21000"));
        let g = Footprint { vram_peak_card: 5, ..Footprint::default() };
        assert!(g.lines()[0].contains("not listed"));
    }

    #[test]
    fn arenas_and_pipeline_caches_get_their_own_lines() {
        let gib = 1u64 << 30;
        let fields: Vec<(String, u64)> = [
            ("smaps.t40.pss_kb", (16 * gib) >> 10),
            ("smaps.t40.arena_heaps", 9),
            ("smaps.t40.other.anon.pss_kb", (5 * gib) >> 10),
            ("smaps.t40.other.arena.pss_kb", 576 << 10),
            ("pipeline_cache.loaded_bytes", 4_899_859_206),
            ("pipeline_cache.saves", 3),
            ("pipeline_cache.merges", 1),
            ("pipeline_cache.save_ms_max", 2100),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        let f = Footprint::from_fields(&fields).unwrap();
        assert_eq!((f.arenas, f.arena_heaps), (576 << 20, 9));
        let text = f.lines().join("\n");
        assert!(text.contains(" 0.56 GiB glibc arenas (9 heaps"), "{text}");
        assert!(text.contains(" 4.56 GiB pipeline caches handed to the driver") && text.contains("3 saves (1 merged, slowest 2100 ms), largest heap copy none (mapped files)"), "{text}");
        assert!(f.json().contains("\"pipeline_cache\":[4899859206,3,1,0,2100]"));
        // A run from before the split keeps the old label and no arena line.
        let old = Footprint::from_fields(&fields[..1]).unwrap().lines().join("\n");
        assert!(!old.contains("glibc arenas (") && !old.contains("pipeline caches"), "{old}");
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
